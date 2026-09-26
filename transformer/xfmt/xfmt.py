"""xfmt (Laatu 2025), single encoder block, for the AIE4ML flow.

Paper architecture (1 block in the paper; DenseT = the paper's table-based Dense):

    Q, K, V = DenseT(16)(x) each
    K2 = P_k(K), V2 = P_v(V)                  # project the SEQUENCE axis N -> 4
    A  = softmax(Q K2^T / 4)                  # (N x 4)
    h  = x + Dense(16)(A V2)
    y  = h + DenseT(16, BN)(DenseT(16, BN)(h))

    before: DenseT(3 -> 16, BN)
    after : GlobalAvgPool -> DenseT(16, BN) -> DenseT(5)
    (no activations are stated for the DenseT layers; they are linear here)

What runs where
---------------
* AIE  : every Dense / DenseT / Add / MatMul, the sequence projections and the pooling.
* PL   : the attention softmax (PL_SOFTMAX).
* DenseT on the PL: the "Ops for PL" column lists "table dense". The PL generator has no
         table/LUT Dense kernel yet (it emits only softmax and layer_norm), and the AIE
         Dense computes the same function, so DenseT runs on the AIE by default.
         PL_TABLE_DENSE lists layers to move once that kernel exists. Adjacent DenseT
         layers cannot both be PL: the PL cut needs an AIE stage between PL layers.

Inference-time rewrites (exact for a trained checkpoint)
--------------------------------------------------------
* BN after each DenseT is folded into it.
* P_k / P_v act on the sequence axis: transpose -> Dense(N -> 4) -> transpose.
* The single-head attention uses the same 4-D (batch, head, N, d) QMatMul form as the
  multi-head models, with one head.

Physical padding (the AIE kernels have minimum tile widths)
-----------------------------------------------------------
* SEQ_LEN : SEQ_VALID padded to a multiple of 16 (only matters for the 8-particle
            variant). Pad rows must be zero; P_k/P_v and pooling weights for pad rows 0.
* PROJ_PAD: the 4 projected keys padded to 32. The Q.K2^T matmul reads its key axis
            in 32-wide slices, so 16 overruns the K2 buffer. The pad keys have zero
            projection weights.
* HEAD_DIM: the 16-wide Q/K/V padded to 32. P_k/P_v transpose K/V so the head dim
            becomes the Dense row axis, and that Dense splits rows in 32-row slices.
            The 1/4 attention scale uses the logical key dim.
* input   : 3 features padded to 8 lanes; the host zero-fills lanes 3-7.
* output  : 5 logits padded to 64 lanes (a single output row must fill a 64 B word).
When loading a trained checkpoint, zero-fill every padded weight row/column.

NOTE: the PL softmax does not honour `cols_valid`, so the 28 zero-score pad keys take
softmax mass while it is on the PL. For an exact result, move the softmax to the AIE
(PL_SOFTMAX = set()): the AIE softmax masks them via `cols_valid`.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Add, Softmax, Reshape, Permute
from tensorflow.keras.optimizers import Adam

from qkeras import QDense, QActivation, quantized_bits, quantized_relu

import hls4ml
from keras.utils import plot_model

from aie_vit_ext import QMatMul, register_aie_vit_extensions
register_aie_vit_extensions()

np.random.seed(42)
tf.random.set_seed(42)

PLATFORM = 'xilinx_vek280_base_202520_1'
PROJECT_NAME = 'xfmt_1enc'

# ── Paper hyper-parameters ──
PAPER_DEPTH = 1
SEQ_VALID = 32           # particles (paper variants: 8 / 16 / 32 / 64)
N_FEATURES = 3
D_MODEL = 16
NUM_HEADS = 1
KEY_DIM = 16
PROJ_LEN = 4             # P_k / P_v project the sequence N -> 4
HEAD_WIDTHS = [16]
NUM_CLASSES = 5


def align(n, a):
    return -(-n // a) * a


# ── Physical (padded) shapes ──
SEQ_LEN = align(SEQ_VALID, 16)
FEAT_PAD = align(N_FEATURES, 8)
D_PAD = align(D_MODEL, 16)
HEAD_DIM = align(KEY_DIM, 32)        # P_k/P_v transpose d into rows; rows split in 32s
PROJ_PAD = align(PROJ_LEN, 32)       # the score matmul reads keys in 32-wide slices
OUT_LANES = align(NUM_CLASSES, 64)   # one output row must fill a 64 B stream word
BATCH = 1
ITERS = 4
COLUMN_START = 1
SHARED_BUFFER_NUM_BUFFERS = 1

PROJECT_NAME = f'{PROJECT_NAME}_s{SEQ_LEN}_d{D_MODEL}_h{NUM_HEADS}'

# ---- Quantizers ----
KQ = quantized_bits(8, 0, alpha=1)   # kernels, [-1, 1)
BQ = quantized_bits(8, 2, alpha=1)   # biases, [-4, 4)
AQ = quantized_bits(8, 2)            # activations, [-4, 4)
SQ = quantized_relu(8, 0)            # softmax outputs, [0, 1)
SCQ = quantized_bits(8, 4)           # attention scores / logits, [-16, 16)


def qdense(x, units, name, relu=False, out_q=AQ):
    """QDense + output quantizer (ReLU fuses into the Dense on the AIE)."""
    x = QDense(units, name=name, kernel_quantizer=KQ, bias_quantizer=BQ)(x)
    return QActivation(quantized_relu(8, 0) if relu else out_q, name=f'{name}_act')(x)


def attention_scale(key_dim):
    """(matmul scale, factor folded into W_q). The fused matmul scale must be 2^-k."""
    s = 1.0 / np.sqrt(key_dim)
    return (s, 1.0) if float(np.log2(s)).is_integer() else (1.0, s)


QK_SCALE, WQ_FOLD = attention_scale(KEY_DIM)


def seq_project(t, name):
    """(N, d) -> (PROJ_PAD, d): a Dense over the sequence axis (P_k / P_v)."""
    t = Permute((2, 1), name=f'{name}_t')(t)
    t = QDense(PROJ_PAD, name=name, kernel_quantizer=KQ, bias_quantizer=BQ, bias_initializer='zeros')(t)
    t = QActivation(AQ, name=f'{name}_act')(t)
    return Permute((2, 1), name=f'{name}_t2')(t)


def to_heads(t, n, name):
    """(n, d) -> (1, n, d): the single-head 4-D layout QMatMul uses."""
    t = Reshape((n, NUM_HEADS, HEAD_DIM), name=f'{name}_split')(t)
    return Permute((2, 1, 3), name=f'{name}_perm')(t)


def linformer_attention(x, prefix):
    n = x.shape[1]

    def project(nm):
        p = QDense(HEAD_DIM, name=f'{prefix}_{nm}', kernel_quantizer=KQ, bias_quantizer=BQ)(x)
        return QActivation(AQ, name=f'{prefix}_{nm}_act')(p)

    q, k, v = project('q'), project('k'), project('v')
    k2 = seq_project(k, f'{prefix}_pk')
    v2 = seq_project(v, f'{prefix}_pv')
    q, k2, v2 = to_heads(q, n, f'{prefix}_q'), to_heads(k2, PROJ_PAD, f'{prefix}_k2'), to_heads(v2, PROJ_PAD, f'{prefix}_v2')
    s = QMatMul(transpose_b=True, scale=QK_SCALE, name=f'{prefix}_qk')([q, k2])   # (1, n, PROJ_PAD)
    s = QActivation(SCQ, name=f'{prefix}_scores_q')(s)
    a = Softmax(axis=-1, name=f'{prefix}_softmax')(s)
    a = QActivation(SQ, name=f'{prefix}_attn_q')(a)
    c = QMatMul(name=f'{prefix}_av')([a, v2])                                      # (1, n, d)
    c = QActivation(AQ, name=f'{prefix}_ctx_q')(c)
    c = Permute((2, 1, 3), name=f'{prefix}_merge_perm')(c)
    c = Reshape((n, HEAD_DIM), name=f'{prefix}_merge')(c)
    return qdense(c, D_PAD, f'{prefix}_proj')                                      # Dense(16)


def encoder_block(x, idx):
    p = f'enc{idx}'
    h = Add(name=f'{p}_res1')([x, linformer_attention(x, prefix=f'{p}_attn')])
    f = qdense(h, D_PAD, f'{p}_ffn_fc1')                   # DenseT(16, BN), BN folded
    f = qdense(f, D_PAD, f'{p}_ffn_fc2')                   # DenseT(16, BN), BN folded
    return Add(name=f'{p}_res2')([h, f])


def global_avg_pool(x, n_valid, name):
    """(N, D) -> (1, D) mean over the N particles: transpose, Dense(1, w=1/N), transpose."""
    x = Permute((2, 1), name=f'{name}_t')(x)
    x = QDense(1, name=name, kernel_quantizer=KQ, bias_quantizer=BQ, bias_initializer='zeros')(x)
    x = QActivation(AQ, name=f'{name}_act')(x)
    return Permute((2, 1), name=f'{name}_t2')(x)


def build_model():
    inp = tf.keras.Input(batch_size=BATCH, shape=(SEQ_LEN, FEAT_PAD), name='inp')
    x = QActivation(AQ, name='inp_q')(inp)
    x = qdense(x, D_PAD, 'embed')                           # DenseT(3 -> 16, BN), BN folded
    x = encoder_block(x, 0)
    x = global_avg_pool(x, SEQ_VALID, 'pool_mean')
    for i, width in enumerate(HEAD_WIDTHS):
        x = qdense(x, width, f'head_fc{i}')                 # DenseT(16, BN), BN folded
    out = qdense(x, OUT_LANES, 'head_out', out_q=SCQ)       # DenseT(5) logits, padded
    return Model(inp, out, name='xfmt_1enc')


def init_inference_weights(model):
    """Pooling = 1/N_valid on real rows; P_k/P_v zero on pad rows and pad keys."""
    w = np.zeros((SEQ_LEN, 1), np.float32)
    w[:SEQ_VALID] = 1.0 / SEQ_VALID
    model.get_layer('pool_mean').set_weights([w, np.zeros(1, np.float32)])
    for nm in ('enc0_attn_pk', 'enc0_attn_pv'):
        pk = model.get_layer(nm)
        k, b = pk.get_weights()
        k[SEQ_VALID:, :] = 0.0
        k[:, PROJ_LEN:] = 0.0
        pk.set_weights([k, np.zeros_like(b)])
    if WQ_FOLD != 1.0:
        wq = model.get_layer('enc0_attn_q')
        wq.set_weights([w * WQ_FOLD for w in wq.get_weights()])


model = build_model()
init_inference_weights(model)
model.compile(optimizer=Adam(1e-3), loss='mse')
model.summary()
plot_model(model, to_file=PROJECT_NAME + '.png', show_shapes=True, show_layer_names=True, rankdir='TB')
model.save(PROJECT_NAME + '.h5')

# ---- Inference ----
particles = np.zeros((BATCH, SEQ_LEN, FEAT_PAD), np.float32)   # pad rows / lanes stay zero
particles[:, :SEQ_VALID, :N_FEATURES] = np.random.uniform(-1, 1, size=(BATCH, SEQ_VALID, N_FEATURES))
logits = model.predict(particles)[:, 0, :NUM_CLASSES]
print('logits:', logits[0], ' predicted class:', int(np.argmax(logits[0])))

# ── HLS config ──
cfg = hls4ml.utils.config_from_keras_model(model, granularity='name')
INT8 = 'fixed<8,3,RND_CONV,SAT,0>'
HCCS = {'B': min(200, 32767 // PROJ_PAD), 'S': 1, 'Dmax': 100}   # calibrate on real data


def _pin(name, prec):
    if name in cfg['LayerName']:
        cfg['LayerName'][name].setdefault('Precision', {})['result'] = prec


PL_SOFTMAX = {'enc0_attn_softmax'}
PL_TABLE_DENSE = set()   # e.g. {'enc0_ffn_fc1'} once the PL generator has a table-Dense kernel

for nm in ('q', 'k', 'v', 'pk', 'pv'):
    _pin(f'enc0_attn_{nm}', INT8)
    _pin(f'enc0_attn_{nm}_linear', INT8)

for name in list(cfg['LayerName']):
    lc = cfg['LayerName'][name]
    if name.endswith('_attn_softmax'):
        lc.update({'approximation': 'hccs', 'hccs': dict(HCCS)})
        lc['cols_valid'] = PROJ_LEN
        if name in PL_SOFTMAX:
            lc['run_on'] = 'pl'
    elif name in PL_TABLE_DENSE:
        _pin(name, INT8)          # a PL cut streams one element width
        lc['run_on'] = 'pl'
    elif name.endswith(('_res1', '_res2')):
        _pin(name, INT8)

print('\nLayer precision summary:')
for nm, lc in cfg['LayerName'].items():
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
    column_start=COLUMN_START,
    shared_buffer_num_buffers=SHARED_BUFFER_NUM_BUFFERS,
    trace_ir=True,
    target='hardware',                     # hardware | aie
    pl_memory='uram',                      # uram | bram
    enable_pl_timing=True,
    pl_data_mover_mode='memory_stream',    # benchmark | memory_stream | external_stream
)

aie_model.compile()   # x86 simulation
aie_model.build()     # AIE build
