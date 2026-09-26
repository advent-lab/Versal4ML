"""xfm (Laatu 2025), single encoder block, for the AIE4ML flow.

Paper architecture (1 block in the paper):

    h = x + MHA(tanh(x), tanh(x), heads=2, key_dim=16)
    y = h + Dense(24, bias=False)(ReLU(BN(Dense(32)(tanh(h)))))

    before: ReLU(BN(Dense(3 -> 24)))
    after : GlobalAvgPool -> 3 x ReLU(BN(Dense(32))) -> Dense(5)

What runs where
---------------
* AIE  : every Dense / Add / MatMul, the pooling and the head.
* PL   : both tanh activations (PL_TANH) and the attention softmax (PL_SOFTMAX), per
         the "Ops for PL" column ("tanh LUT and SM").
* Host : nothing beyond feeding the padded input and reading the 5 logits.

NOTE: tanh has no AIE kernel, and the PL generator currently emits only softmax and
layer_norm kernels. The conversion (IR, placement) succeeds, but writing the project
stops at the first tanh until the PL generator gains an activation (LUT) kernel.

Inference-time rewrites (exact for a trained checkpoint)
--------------------------------------------------------
* Every BN directly after a Dense is folded into that Dense (ReLU stays fused).
* Dense(24, bias=False) keeps a zero bias (the AIE Dense always takes a bias).
* GlobalAvgPool over the particles = transpose -> Dense(1, w=1/N) -> transpose. The
  backend has no pooling op; this maps onto the AIE matmul kernel.

Physical padding (the AIE kernels have minimum tile widths)
-----------------------------------------------------------
* SEQ_LEN : SEQ_VALID padded to a multiple of 16 (only matters for the 8-particle
            variant). Pad rows must be zero; the pooling weights for pad rows must be 0.
* input   : 3 features padded to 8 lanes; the host zero-fills lanes 3-7.
* D_PAD   : the 24-wide model padded to 32 lanes (the PL tanh streams whole 16-lane
            beats per row).
* output  : 5 logits padded to 64 lanes (a single output row must fill a 64 B word).
When loading a trained checkpoint, zero-fill every padded weight row/column.

NOTE: the PL softmax does not honour `cols_valid`; with SEQ_VALID < SEQ_LEN the padded
keys take softmax mass. `cols_valid` is set so an AIE softmax would be exact.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Add, Softmax, Activation, Reshape, Permute
from tensorflow.keras.optimizers import Adam

from qkeras import QDense, QActivation, quantized_bits, quantized_relu

import hls4ml
from keras.utils import plot_model

from aie_vit_ext import QMatMul, register_aie_vit_extensions
register_aie_vit_extensions()

np.random.seed(42)
tf.random.set_seed(42)

PLATFORM = 'xilinx_vek280_base_202520_1'
PROJECT_NAME = 'xfm_1enc'

# ── Paper hyper-parameters ──
PAPER_DEPTH = 1
SEQ_VALID = 32           # particles (paper variants: 8 / 16 / 32 / 64)
N_FEATURES = 3
D_MODEL = 24
NUM_HEADS = 2
KEY_DIM = 16
FFN_HIDDEN = 32
HEAD_WIDTHS = [32, 32, 32]
NUM_CLASSES = 5


def align(n, a):
    return -(-n // a) * a


# ── Physical (padded) shapes ──
SEQ_LEN = align(SEQ_VALID, 16)
FEAT_PAD = align(N_FEATURES, 8)
D_PAD = align(D_MODEL, 16)
HEAD_DIM = align(KEY_DIM, 16)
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


def multi_head_attention(x, prefix):
    n = x.shape[1]
    inner = NUM_HEADS * HEAD_DIM

    def project(nm):
        p = QDense(inner, name=f'{prefix}_{nm}', kernel_quantizer=KQ, bias_quantizer=BQ)(x)
        p = QActivation(AQ, name=f'{prefix}_{nm}_act')(p)
        p = Reshape((n, NUM_HEADS, HEAD_DIM), name=f'{prefix}_{nm}_split')(p)
        return Permute((2, 1, 3), name=f'{prefix}_{nm}_perm')(p)

    q, k, v = project('q'), project('k'), project('v')
    s = QMatMul(transpose_b=True, scale=QK_SCALE, name=f'{prefix}_qk')([q, k])
    s = QActivation(SCQ, name=f'{prefix}_scores_q')(s)
    a = Softmax(axis=-1, name=f'{prefix}_softmax')(s)
    a = QActivation(SQ, name=f'{prefix}_attn_q')(a)
    c = QMatMul(name=f'{prefix}_av')([a, v])
    c = QActivation(AQ, name=f'{prefix}_ctx_q')(c)
    c = Permute((2, 1, 3), name=f'{prefix}_merge_perm')(c)
    c = Reshape((n, inner), name=f'{prefix}_merge')(c)
    return qdense(c, D_PAD, f'{prefix}_proj')


def encoder_block(x, idx):
    p = f'enc{idx}'
    t = Activation('tanh', name=f'{p}_tanh_attn')(x)
    h = Add(name=f'{p}_res1')([x, multi_head_attention(t, prefix=f'{p}_attn')])
    t = Activation('tanh', name=f'{p}_tanh_ffn')(h)
    f = qdense(t, FFN_HIDDEN, f'{p}_ffn_fc1', relu=True)   # ReLU(BN(Dense(32))), BN folded
    f = qdense(f, D_PAD, f'{p}_ffn_fc2')                   # Dense(24, bias=False): zero bias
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
    x = qdense(x, D_PAD, 'embed', relu=True)                # ReLU(BN(Dense(3 -> 24))), BN folded
    x = encoder_block(x, 0)
    x = global_avg_pool(x, SEQ_VALID, 'pool_mean')
    for i, width in enumerate(HEAD_WIDTHS):
        x = qdense(x, width, f'head_fc{i}', relu=True)      # ReLU(BN(Dense(32))), BN folded
    out = qdense(x, OUT_LANES, 'head_out', out_q=SCQ)       # Dense(5) logits, padded
    return Model(inp, out, name='xfm_1enc')


def init_inference_weights(model):
    """Pooling weights = 1/N_valid on real rows, 0 on pad rows; zero FFN fc2 bias."""
    w = np.zeros((SEQ_LEN, 1), np.float32)
    w[:SEQ_VALID] = 1.0 / SEQ_VALID
    model.get_layer('pool_mean').set_weights([w, np.zeros(1, np.float32)])
    fc2 = model.get_layer('enc0_ffn_fc2')
    k, b = fc2.get_weights()
    fc2.set_weights([k, np.zeros_like(b)])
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
HCCS = {'B': min(200, 32767 // SEQ_LEN), 'S': 1, 'Dmax': 100}   # calibrate on real data


def _pin(name, prec):
    if name in cfg['LayerName']:
        cfg['LayerName'][name].setdefault('Precision', {})['result'] = prec


PL_SOFTMAX = {'enc0_attn_softmax'}
PL_TANH = {'enc0_tanh_attn', 'enc0_tanh_ffn'}

# The embedding's ReLU output is also the residual input, and the residual Add needs
# lhs/rhs/output in one storage type; keep it signed int8 (ReLU values fit).
_pin('embed_act', INT8)

for nm in ('q', 'k', 'v'):
    _pin(f'enc0_attn_{nm}', INT8)
    _pin(f'enc0_attn_{nm}_linear', INT8)

for name in list(cfg['LayerName']):
    lc = cfg['LayerName'][name]
    if name.endswith('_attn_softmax'):
        lc.update({'approximation': 'hccs', 'hccs': dict(HCCS)})
        lc['cols_valid'] = SEQ_VALID
        if name in PL_SOFTMAX:
            lc['run_on'] = 'pl'
    elif name in PL_TANH:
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
