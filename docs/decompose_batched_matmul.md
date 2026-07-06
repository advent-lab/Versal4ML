# `decompose_batched_matmul` pass

Source: [`src/aie4ml/passes/decompose_batched_matmul.py`](../src/aie4ml/passes/decompose_batched_matmul.py)

## High-level overview

`decompose_batched_matmul.py` is the compiler pass that makes **multi-head attention
actually runnable on the AIE array** — it's the missing piece behind the batched-matmul
problem the ViT model hits.

**The core problem it solves:** The AIE matmul kernel is a **2-D GEMM**. But multi-head
attention produces a *batched* (4-D) matmul — `(1, H, N, Dh)` operands, one matmul per
head. That can't run on a 2-D kernel directly. Rather than force the user to rewrite their
Keras model, this pass keeps the model exactly as written (single Q/K/V `Dense`, `Reshape`
into heads, batched `QMatMul`, `Softmax`) and **mathematically expands the batched matmul
into H parallel rank-2 matmuls** at the IR level.

**What it does, in one sentence:** find each attention block (anchored on the Q·Kᵀ score
matmul), and rewrite the whole `QK → softmax → AV` batched sub-graph into per-head
`slice → matmul → softmax → matmul` chains whose results are `concat`-ed back together — a
lowering that is bit-for-bit equivalent but expressed entirely in ops the AIE backend can
place.

It also does the **physical-alignment bookkeeping**: it pins cascade partitioning
(`cas_num` / `cas_length`) on the Q/K/V and output projection `Dense` layers so each
per-head slice lines up to exactly one hardware port (no packed sub-port slicing).

Where it sits: it's an `AIEPass` that runs on the logical IR *after* lowering/fusion but
*before* the resolver — by the time `Resolve` runs, every `batched_matmul` is gone,
replaced by plain `matmul`/`softmax`/`slice`/`concat` nodes that already have resolvers.

---

## The graph rewrite (before → after)

```
INPUT PATTERN (as lowered from the Keras ViT, per attention block)
─────────────────────────────────────────────────────────────────

  dense_q ─ act_q ─(reshape→transpose)─┐
                                        ├─► qk ─[act]─► softmax ─[act]─┐
  dense_k ─ act_k ─(reshape→transpose)─┘  (batched_matmul, tb=True)   │
                                                                       ▼
  dense_v ─ act_v ─(reshape→transpose)──────────────────────────────► av ─[act]─(transpose→reshape)─► proj
                                                                (batched_matmul)

                                   ▲ head geometry read from operand shape (…, H, N, Dh)


REWRITTEN (for each head h = 0 … H-1)
─────────────────────────────────────────────────────────────────

           ┌── slice(act_q, h·Dh, Dh) = q_h ─────────────────┐
           │                                                  ├─► matmul ─► score_h ─► softmax ─► attn_h ─┐
           ├── slice(act_k, h·Dh, Dh) = k_h ─► transpose = kᵀ─┘   (×1/√Dh scale)                          │
  act_q ───┤                                                                                              ├─► matmul ─► ctx_h ─┐
  act_k    ├── slice(act_v, h·Dh, Dh) = v_h ───────────────────────────────────────────────────────────►─┘                   │
  act_v ───┘                                                                                                                  ▼
                                                                                          concat([ctx_0 … ctx_{H-1}]) ─► proj
                                                                                          (last axis, back to (1, N, D))
```

The single Q/K/V `Dense` projections stay untouched — only the **batched matmul + softmax**
in the middle get expanded per-head, and a `concat` re-merges the heads before the output
projection.

---

## Workflow tree (call structure of `transform`)

```
transform(ctx)
│
├─ 1. FIND ANCHORS
│     └─ scan graph.nodes for op_type == 'batched_matmul' AND metadata['transpose_b']==True
│        (each such node = one attention block's Q·Kᵀ score matmul)
│
├─ 2. FOR EACH anchor qk:  _decompose_attention_block(graph, qk)
│     │
│     ├─ (a) READ GEOMETRY
│     │      • lhs, rhs = qk operands 'lhs'/'rhs';  scale = qk.metadata['scale']
│     │      • from lhs shape (…, H, N, Dh):  n_tokens, head_dim, n_heads = prod(shape[:-2])
│     │
│     ├─ (b) TRACE OPERANDS BACK TO PROJECTIONS        ── _trace_projection()
│     │      • act_q  ← walk lhs back over (transpose/reshape/activation) to the Dense output
│     │      • act_k  ← same for rhs
│     │      • verify embed_dim == n_heads · head_dim
│     │
│     ├─ (c) WALK FORWARD THROUGH THE BLOCK            ── _forward_skip_acts()
│     │      qk.out ─skip acts→ softmax ─skip acts→ av(batched_matmul)
│     │      • capture score_prec, attn_prec, softmax axis + directives
│     │      • act_v ← _trace_projection(av 'rhs')
│     │      • av.out ─skip acts→ (transpose→reshape merge) → merge_out → proj_consumers
│     │      • every node walked over is recorded in `dead`
│     │
│     ├─ (d) BUILD PER-HEAD CHAINS  (loop h = 0 … H-1)
│     │      ├─ q_h    = _make_slice(act_q, h·Dh, Dh)
│     │      ├─ k_h    = _make_slice(act_k, h·Dh, Dh)
│     │      ├─ kt_h   = _make_transpose_last2(k_h)
│     │      ├─ score_h= _make_matmul(q_h, kt_h, scale=1/√Dh)   → out (1,N,N)
│     │      ├─ attn_h = _make_softmax(score_h, axis, directives)
│     │      ├─ v_h    = _make_slice(act_v, h·Dh, Dh)
│     │      └─ ctx_h  = _make_matmul(attn_h, v_h)              → out (1,N,Dh)
│     │
│     ├─ (e) MERGE HEADS
│     │      └─ concat_out = _make_concat([ctx_0…ctx_{H-1}], last axis)  → (1,N,D)
│     │         (op_type 'concat' → later folded into a concat_view trait, NOT the legacy path)
│     │
│     ├─ (f) REWIRE + ALIGN PORTS
│     │      ├─ point each proj consumer's input from merge_out → concat_out (fix inputs+roles)
│     │      ├─ output proj Dense:  _force_parallelism('cas_length', H)   # K split by head
│     │      └─ Q/K/V proj Dense:   _force_parallelism('cas_num', H)      # 1 head per out port
│     │
│     └─ (g) _purge(graph, dead)   ── drop all matched batched nodes/tensors
│
├─ 3. GUARD
│     └─ any remaining 'batched_matmul' not in a matched block
│        → raise NotImplementedError (only scaled-dot-product attention is supported)
│
└─ 4. _reorder_topologically(graph)   ── Kahn-style sort so producers precede consumers
```

**Supporting helpers** (leaf utilities used by the tree above):

```
node constructors ──► _new_tensor, _make_slice, _make_transpose_last2,
                      _make_matmul, _make_softmax, _make_concat
                      (each: create OpNode + output TensorVar, wire inputs/roles, add to graph)

traversal ──────────► _trace_projection   (walk back over view/act producers)
                      _forward_skip_acts   (walk forward over pure requant activations)

alignment ──────────► _force_parallelism   (setdefault a cascade partition directive;
                                            user-pinned values win)

misc ───────────────► _replace_last2 (shape rewrite), _dialect (inherit),
                      _purge (delete dead nodes), _reorder_topologically (Kahn sort)
```

## Two subtle-but-important design choices

- It slices the **Dense projection output directly** (walking *through* the requant
  activation), because `FuseActivationCasts` has already folded that activation into the
  Dense — so a per-head slice aligns cleanly to the Dense's output ports
  (see lines 45–49).
- The merge `concat` is deliberately **not** tagged `layer_class='Concatenate'`
  (lines 305–309), so it goes through the newer `concat_view` / shared-buffer path instead
  of the legacy `concat_resolved` machinery.
