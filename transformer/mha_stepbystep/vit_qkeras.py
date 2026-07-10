# %%
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Add, Softmax, LayerNormalization, Reshape, Permute,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.initializers import RandomNormal

from qkeras import QDense, QActivation, quantized_bits, quantized_relu

import hls4ml
from keras.utils import plot_model

# Custom ViT layers (QMatMul / TakeClassToken) + their hls4ml/AIE registration.
# The AIE backend keeps this multi-head-attention architecture intact and lowers
# the batched 4-D QMatMul into per-head rank-2 matmul instances automatically.
from aie_vit_ext import QMatMul, TakeClassToken, register_aie_vit_extensions
register_aie_vit_extensions()

# %%
np.random.seed(42)
tf.random.set_seed(42)

# %%

PLATFORM = 'xilinx_vek280_base_202520_1'

# Base name; a "_s{SEQ_LEN}_d{EMBED_DIM}_h{NUM_HEADS}" suffix is appended once the
# config constants are defined, so the project dir always reflects the real shapes.
PROJECT_NAME = 'ViT_Transformer_qkeras'

# Quantized ViT-Tiny (QKeras)
# **Vision Transformer (ViT-Tiny)** using the QKeras functional API.
# Weighted layers (patch projection, Q/K/V, MLP, classifier) are quantized `QConv2D`/`QDense`.
# The transformer math maps onto the AIE4ML op library:
#   * **MatMul**      → `QMatMul` (Q·Kᵀ and attn·V, the two purple MatMul blocks)
#   * **Softmax**     → `keras.layers.Softmax` (green SoftMax block)
#   * **LayerNorm**   → `keras.layers.LayerNormalization` (yellow Norm blocks)
#   * **Elementwise** → `keras.layers.Add` (the residual `+` in the encoder)
# ViT-Tiny reference config: embed_dim=192, heads=3, head_dim=64, depth=12, mlp=768,
# seq_len=197 (224×224 image, 16×16 patches → 196 tokens + 1 class token).
# Depth-12 at seq_len 197 is very large to *simulate* on AIE, so the defaults below
# use a reduced seq_len/depth. Bump them back to the reference values for the full model.

# %%
# ---- Shared quantizers (keep consistent with the rest of the tutorial) ----
KQ = quantized_bits(8, 0, alpha=1)   # kernels, [-1, 1)
BQ = quantized_bits(8, 2, alpha=1)   # biases, [-4, 4)
AQ = quantized_bits(8, 2)            # generic activations (signed), [-4, 4)
SQ = quantized_relu(8, 0)            # softmax outputs: unsigned [0, 1), full 8-bit resolution
SCQ = quantized_bits(8, 4)           # attention scores / logits, [-16, 16) — calibrate on real data

# %%
# QMatMul is imported from aie_vit_ext (registered with hls4ml + the AIE backend).

# %%
def mlp_block(x, dim, hidden, prefix):
    """Encoder MLP: Dense → GELU-ish ReLU → Dense (the blue MLP block)."""
    x = QDense(hidden, name=f"{prefix}_fc1",
               kernel_quantizer=KQ, bias_quantizer=BQ)(x)
    x = QActivation(quantized_relu(8, 0), name=f"{prefix}_act")(x)
    x = QDense(dim, name=f"{prefix}_fc2",
               kernel_quantizer=KQ, bias_quantizer=BQ)(x)
    return QActivation(AQ, name=f"{prefix}_out")(x)

# %%
def multi_head_attention(x, dim, heads, prefix):
    """Scaled dot-product multi-head attention (both attention diagrams)."""
    head_dim = dim // heads
    scale = 1.0 / np.sqrt(head_dim)
    n = x.shape[1]

    def project(name):
        # Linear → (batch, N, D) → (batch, N, H, Dh) → (batch, H, N, Dh)
        p = QDense(dim, name=f"{prefix}_{name}",
                   kernel_quantizer=KQ, bias_quantizer=BQ)(x)
        p = QActivation(AQ, name=f"{prefix}_{name}_q")(p)
        p = Reshape((n, heads, head_dim), name=f"{prefix}_{name}_split")(p)
        return Permute((2, 1, 3), name=f"{prefix}_{name}_perm")(p)

    q, k, v = project("q"), project("k"), project("v")

    # Q·Kᵀ / sqrt(d)  (first MatMul + Scale)
    scores = QMatMul(transpose_b=True, scale=scale, name=f"{prefix}_qk")([q, k])
    scores = QActivation(SCQ, name=f"{prefix}_scores_q")(scores)

    # SoftMax over the key axis
    attn = Softmax(axis=-1, name=f"{prefix}_softmax")(scores)
    attn = QActivation(SQ, name=f"{prefix}_attn_q")(attn)

    # attn·V  (second MatMul)
    ctx = QMatMul(name=f"{prefix}_av")([attn, v])          # (batch, H, N, Dh)
    ctx = QActivation(AQ, name=f"{prefix}_ctx_q")(ctx)

    # Merge heads: (batch, H, N, Dh) → (batch, N, H, Dh) → (batch, N, D)
    ctx = Permute((2, 1, 3), name=f"{prefix}_merge_perm")(ctx)
    ctx = Reshape((n, dim), name=f"{prefix}_merge")(ctx)

    # Output projection (the top "Linear" in the MHA diagram)
    out = QDense(dim, name=f"{prefix}_proj",
                 kernel_quantizer=KQ, bias_quantizer=BQ)(ctx)
    return QActivation(AQ, name=f"{prefix}_proj_out")(out)

# %%
def encoder_block(x, dim, heads, mlp_hidden, idx):
    """ViT Transformer Encoder Block."""
    p = f"enc{idx}"

    # Norm → MHA → residual add
    h = LayerNormalization(epsilon=2**-10, name=f"{p}_ln1")(x)
    h = multi_head_attention(h, dim, heads, prefix=f"{p}_attn")
    x = Add(name=f"{p}_res1")([x, h]) # Residual

    # Norm → MLP → residual add
    h = LayerNormalization(epsilon=2**-10, name=f"{p}_ln2")(x)
    h = mlp_block(h, dim, mlp_hidden, prefix=f"{p}_mlp")
    x = Add(name=f"{p}_res2")([x, h]) # Residual
    return x

# %%
# TakeClassToken is imported from aie_vit_ext. The model consumes *pre-embedded*
# tokens (host-side [class] token + positional embeddings), token 0 = class token.
# The AIE backend lowers it to a single-token slice op.

# %%
def build_vit_tiny(
    seq_len=196,        # tokens per image, incl. the [class] token at index 0
                        # (ViT-Tiny reference @224/16: 14*14 patches + 1 = 197)
    embed_dim=192,      # ViT-Tiny
    heads=3,            # ViT-Tiny  → head_dim = 64
    depth=1,            # ViT-Tiny reference: 12
    mlp_hidden=None,    # defaults to 4 × embed_dim (ViT-Tiny: 768)
    num_classes=10,     # ViT-Tiny reference: 1000
    batch_size=1,
):
    assert embed_dim % heads == 0, "embed_dim must be divisible by heads"
    if mlp_hidden is None:
        mlp_hidden = 4 * embed_dim

    # (batch, seq_len, embed_dim) — pre-embedded token sequence (see TakeClassToken)
    inp = tf.keras.Input(batch_size=batch_size, shape=(seq_len, embed_dim), name='inp')
    x = QActivation(AQ, name="embed_q")(inp)

    # Transformer encoder stack
    for i in range(depth):
        x = encoder_block(x, embed_dim, heads, mlp_hidden, idx=i)

    # Classification head: LayerNorm → per-token Dense (host slices [class] token).
    # TakeClassToken is intentionally NOT applied on-device: a single-token slice is
    # always a sub-tile of a cascade core's output, so slicing token 0 off the
    # token-parallel head LayerNorm strands the other cascade cores' output ports
    # (aiecompiler 77-941). Instead the head Dense runs over the full sequence,
    # producing (b, seq_len, C); the host takes token 0's logits.
    #
    # C is padded up to the 128-bit PLIO word (16 int8) so the graph-output feature
    # dim is 32-bit word-addressable — a raw width of 10 (10 bytes) fails the DMA
    # alignment gate (aiecompiler 77-5694). The host slices the real `num_classes`
    # back out of the padded logits (see the inference block).
    PLIO_ALIGN = 16    # int8 elements per 128-bit PLIO word
    padded_classes = -(-num_classes // PLIO_ALIGN) * PLIO_ALIGN
    x = LayerNormalization(epsilon=2**-10, name="head_ln")(x)
    x = QDense(padded_classes, name="head",
               kernel_quantizer=KQ, bias_quantizer=BQ)(x)        # (b, seq_len, C_pad)
    out = QActivation(SCQ, name="output_quant")(x)

    return Model(inp, out, name="vit_tiny")

# %%
# Reduced config for AIE. Full ViT-Tiny reference: SEQ_LEN=197 (224/16 → 14×14
# patches + CLS), NUM_ENCODERS=12.
#
# EMBED_DIM/NUM_HEADS are the ViT-Tiny reference values. head_dim = 192/3 = 64, so
# the 1/sqrt(head_dim)=1/8 attention scale stays a power of two — required by the
# fused matmul output-scale, which only implements shift-based scaling.
#
# SEQ_LEN must be a multiple of 32 (the int8 softmax vector width) and is capped at
# 160 by MLP fc1 tile memory: cas_num maxes out at 8, so fc1's per-core output tile
# is SEQ_LEN * ceil(768/8) = SEQ_LEN * 96 bytes and must fit one 16 KB bank
# (SEQ_LEN <= 170). Reaching the reference 197 needs token-axis blocking in the
# matmul family, which does not exist yet (cas_num splits N, cas_length splits K,
# nothing splits M).
#
# LayerNorm cas_num is no longer hardcoded: it is computed as the smallest split
# that fits a bank (see _ln_min_cas_num in the HLS-config section), so the config
# scales with SEQ_LEN — 64 keeps LN on one core, 128/160 use two, all with a low
# memtile port count. 64 remains the simplest hardware bring-up point.
SEQ_LEN = 128
EMBED_DIM = 192                    # ViT-Tiny; need not be a power of two
NUM_HEADS = 3                      # head_dim = EMBED_DIM // NUM_HEADS = 64
BATCH = 1
ITERS = 4
NUM_CLASSES = 10
NUM_ENCODERS = 1

# Make the project dir reflect the real shapes (see PROJECT_NAME note above).
PROJECT_NAME = f'{PROJECT_NAME}_s{SEQ_LEN}_d{EMBED_DIM}_h{NUM_HEADS}'

model = build_vit_tiny(
    seq_len=SEQ_LEN,
    embed_dim=EMBED_DIM,
    heads=NUM_HEADS,
    depth=NUM_ENCODERS,
    num_classes=NUM_CLASSES,
    batch_size=BATCH,
)

model.compile(optimizer=Adam(1e-3), loss="mse")

model.summary()

# %%
plot_model(
    model,
    to_file=PROJECT_NAME + ".png",
    show_shapes=True,
    show_dtype=False,
    show_layer_names=True,
    rankdir="TB",   # vertical layout
)

model.save(PROJECT_NAME + ".h5")

# %%
# ---- Inference ----
# The model takes pre-embedded tokens, not raw images:
# a float32 tensor of shape (BATCH, SEQ_LEN, EMBED_DIM), token 0 = [class] token.
tokens = np.random.uniform(-1, 1, size=(BATCH, SEQ_LEN, EMBED_DIM)).astype(np.float32)

seq_logits = model.predict(tokens)                   # (BATCH, SEQ_LEN, padded_classes)
# Host post-processing: take the [class] token (row 0), then the real NUM_CLASSES
# logits — the remaining columns are PLIO alignment padding (see build_vit_tiny).
logits = seq_logits[:, 0, :NUM_CLASSES]              # (BATCH, NUM_CLASSES)
probs = tf.nn.softmax(logits, axis=-1).numpy()       # class probabilities
pred = int(np.argmax(probs, axis=-1)[0])
print("logits:", logits[0])
print("predicted class:", pred, "  p =", probs[0, pred])

# %%
# ---- Reloading the saved .h5 later ----
# The file contains custom + QKeras layers, so load_model needs custom_objects:
#
#   from qkeras.utils import _add_supported_quantized_objects
#   co = {}
#   _add_supported_quantized_objects(co)
#   co["QMatMul"] = QMatMul
#   co["TakeClassToken"] = TakeClassToken
#   model = tf.keras.models.load_model(PROJECT_NAME + ".h5", custom_objects=co)

# ── HLS config ──
cfg = hls4ml.utils.config_from_keras_model(model, granularity='name')

# int8 storage matching QKeras quantized_bits(8, 2): signed, 5 fractional bits.
# (ap_fixed<8,3> == 8 bits, 3 integer → 5 fractional == quantized_bits(8,2).)
INT8 = 'fixed<8,3,RND_CONV,SAT,0>'

# HCCS integer-softmax approximation parameters. cols == SEQ_LEN, and the kernel
# needs cols*B <= 32767 and B - S*Dmax >= 0. CALIBRATE these on real data for
# accuracy — the values below are only known-legal placeholders.
HCCS = {'B': 200, 'S': 1, 'Dmax': 100}


def _pin(name, prec):
    if name in cfg['LayerName']:
        cfg['LayerName'][name].setdefault('Precision', {})['result'] = prec


def _ln_min_cas_num(rows, feat, elem_bytes=1, bank_bytes=16384, max_cas=8):
    """Smallest LayerNorm cas_num that fits one core's tile in a single bank.

    The int8 LN kernel needs the whole feature row per core, so only the token
    (row) axis is split across `cas_num` cores; each core then holds
    (rows / cas_num) * feat * elem_bytes and that must be <= one 16 KB bank.
    We take the SMALLEST cas_num that fits (not the resolver's default, which is
    the largest): fewer cores means fewer memtile stream ports, and an 8-way LN
    maxes out the memtile's 8 ports and makes the router fail (aiecompiler
    35-3166). cas_num must also divide `rows` exactly. This scales the config
    with SEQ_LEN automatically: cas_num=1 at 64 tokens, 2 at 128/160, etc.
    """
    for d in range(1, max_cas + 1):
        if rows % d == 0 and (rows // d) * feat * elem_bytes <= bank_bytes:
            return d
    raise ValueError(
        f'LayerNorm rows={rows} feat={feat} does not fit one {bank_bytes}B bank '
        f'even split across {max_cas} cores; SEQ_LEN is too large for on-core LN.'
    )


# int8 LN, so 1 byte/elem. All LayerNorms here normalise over EMBED_DIM, so one
# value applies to every LN (encoder ln1/ln2 and the head_ln).
LN_CAS_NUM = _ln_min_cas_num(SEQ_LEN, EMBED_DIM)


# Q/K/V projections feed the per-head matmuls. The fused QActivation leaves the
# Dense output at int16 unless int8 is pinned on BOTH the Dense and its _linear.
# Address them by exact name so the softmax-output activation ("enc{i}_attn_attn_q",
# which must stay unsigned for HCCS) is NOT caught by an "_attn_q" suffix match.
for i in range(NUM_ENCODERS):
    for nm in ('q', 'k', 'v'):
        base = f'enc{i}_attn_{nm}'
        _pin(base, INT8)
        _pin(base + '_linear', INT8)

for name in list(cfg['LayerName']):
    if name.endswith('_softmax'):
        # Batched Softmax; the AIE backend copies these knobs to each per-head
        # Softmax it emits when decomposing the batched attention.
        cfg['LayerName'][name].update({'approximation': 'hccs', 'hccs': dict(HCCS)})
    elif name.endswith(('_res1', '_res2')):
        _pin(name, INT8)          # residual Add needs lhs/rhs/output to share storage
    elif name.endswith(('_ln1', '_ln2')) or name == 'head_ln':
        _pin(name, INT8)          # int8 LayerNorm so epsilon 2**-10 is representable
        # LayerNorm cascade width, set to the SMALLEST value that fits a bank
        # (see _ln_min_cas_num). The resolver's own default is the LARGEST that
        # fits (it scans cas_num 8→1), which makes both the LN output buffer and
        # the graph-input distribution buffer 8-way ported; a memtile has only 8
        # stream ports (MaxMemTileInPorts=8), so an 8-way LN maxes the memtile
        # switch and the router fails (aiecompiler 35-3166). Pinning the minimum
        # keeps the port count low: cas_num=1 at SEQ_LEN=64, 2 at 128/160.
        cfg['LayerName'][name]['cas_num'] = LN_CAS_NUM
        cfg['LayerName'][name]['cas_length'] = 1

# NOTE: the head/port alignment needed to slice each attention head out of the
# single Q/K/V projection (cas_num=H on Q/K/V, cas_length=H on the output proj) is
# applied automatically by the DecomposeBatchedMatmul backend pass.

print('\nLayer precision summary:')
for nm, lc in cfg.get('LayerName', {}).items():
    print(f"  {nm}: {lc.get('Precision', {})}")


# ── AIE conversion ──
aie_model = hls4ml.converters.convert_from_keras_model(
    model,
    hls_config=cfg,
    output_dir='proj_aie_' + PROJECT_NAME,
    backend='aie',
    project_name='proj_aie_' + PROJECT_NAME,
    batch_size=BATCH,
    iterations=ITERS,
    part=PLATFORM,
    trace_ir=True,  # dump logical IR after every pass
)

#aie_model.write()
aie_model.compile() # x86/ simulation
aie_model.build() # target AI Engine simulation, cycle accurate