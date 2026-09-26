"""ParT (plain, Particle Transformer paper), single particle-attention block, for AIE4ML.

Paper architecture (the paper stacks PAPER_DEPTH particle blocks + 2 class blocks):

    particle block:
        a = MHA(LN(x), LN(x), heads=8, key_dim=16, mask=pad)
        a = a * repeat(c_attn[8], 16)              # learned per-head scale after out_proj
        h = x + LN(a)
        f = Dense(128)(LN(GELU(Dense(512)(LN(h)))))
        y = f + w_resid[128] * h

    before: BN(17) -> 3 x [LN, Dense, GELU] with widths 128, 512, 128
    after : 2 class-attention blocks (query = learned class token) -> LN -> Dense(10) -> softmax

What runs where
---------------
* Host : the embedding, BN(17) -> 3 x [LN, Dense, GELU]. With it on the array the graph
         needs 54 shared buffers (one memtile each) against 37 memtile columns, so the
         model consumes embedded particles (SEQ_LEN x 128), as the earlier ParT script did.
* AIE  : the particle block's Dense/MatMul/Add layers and the LayerNorms that cannot
         move to the PL (see below).
* PL   : every GELU, the attention softmax and the remaining LayerNorms.
* Host : the 2 class-attention blocks and the classifier. They attend from a learned
         class token, which would need a second model input (the backend supports one).

PL placement rule
-----------------
The "Ops for PL" column puts LN, GELU and softmax on the PL, but the PL cut requires an
AIE stage between two PL layers. Every GELU is directly followed by a LayerNorm, so those
LayerNorm (the FFN's inner LN) stays on the AIE. The pre-attention LN reads the graph
input, which has no AIE stage in front of it to cut against, so it stays on the AIE too.
PL_LAYERNORM lists the ones that can move.

Inference-time rewrites (exact for a trained checkpoint)
--------------------------------------------------------
* c_attn (per-head scale after out_proj) is folded into the out_proj kernel/bias.
* w_resid * h is a per-feature scale, emitted as a diagonal Dense (`enc0_w_resid`).

NOTE: at the paper size this block does not fit the VEK280 today. The 512-wide inner
LayerNorm needs 4 cores (128 x 512 int8 per bank), so its input/output buffers carry 4
readers and 4 writers. Two such buffers would overrun a memtile's 6 DMA channels if
collocated, which makes the placer pin every shared buffer to its own memtile: 46 buffers
against 37 memtile columns (collocation.py). A 2-way split does not fit tile memory, and
the PL placement choice changes the count by only +-2. Lower SEQ_VALID or FFN_HIDDEN to
build it, or add multi-buffer memtile packing to the backend.
NOTE: GELU has no AIE kernel, and the PL generator currently emits only softmax and
layer_norm kernels. The conversion (IR, placement) succeeds, but writing the project
stops at the GELU until the PL generator gains an activation kernel.
NOTE: the PL softmax does not honour `cols_valid`; with SEQ_VALID < SEQ_LEN the padded
keys take softmax mass. `cols_valid` is set so an AIE softmax would be exact.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Add, Softmax, LayerNormalization, Activation, Reshape, Permute
from tensorflow.keras.optimizers import Adam

from qkeras import QDense, QActivation, quantized_bits, quantized_relu

import hls4ml
from keras.utils import plot_model

from aie_vit_ext import QMatMul, register_aie_vit_extensions
register_aie_vit_extensions()

np.random.seed(42)
tf.random.set_seed(42)

PLATFORM = 'xilinx_vek280_base_202520_1'
PROJECT_NAME = 'ParT_plain_1enc'

# ── Paper hyper-parameters ──
PAPER_DEPTH = 8          # particle blocks in the paper (+ 2 class blocks); built here: 1
SEQ_VALID = 128          # real particle count (up to 128; the code trims padding)
N_FEATURES = 17          # per-particle input features (embedded on the host)
D_MODEL = 128
NUM_HEADS = 8
KEY_DIM = 16
FFN_HIDDEN = 512         # 4x
EMBED_WIDTHS = [128, 512, 128]


def align(n, a):
    return -(-n // a) * a


# ── Physical (padded) shapes ──
SEQ_LEN = align(SEQ_VALID, 16)
HEAD_DIM = align(KEY_DIM, 16)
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
SCQ = quantized_bits(8, 4)           # attention scores, [-16, 16)


def qdense(x, units, name):
    x = QDense(units, name=name, kernel_quantizer=KQ, bias_quantizer=BQ)(x)
    return QActivation(AQ, name=f'{name}_act')(x)


def layer_norm(x, name):
    return LayerNormalization(epsilon=2**-10, name=name)(x)


def gelu(x, name):
    return Activation('gelu', name=name)(x)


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
    return qdense(c, D_MODEL, f'{prefix}_proj')            # c_attn folded in here


def particle_block(x, idx):
    p = f'enc{idx}'
    u = layer_norm(x, f'{p}_ln_attn')                      # reads the graph input -> AIE
    a = multi_head_attention(u, prefix=f'{p}_attn')
    a = layer_norm(a, f'{p}_ln_post_attn')
    h = Add(name=f'{p}_res1')([x, a])
    f = layer_norm(h, f'{p}_ln_ffn')
    f = qdense(f, FFN_HIDDEN, f'{p}_ffn_fc1')
    f = gelu(f, f'{p}_ffn_gelu')
    f = layer_norm(f, f'{p}_ln_ffn_inner')                 # follows a PL GELU -> AIE
    f = qdense(f, D_MODEL, f'{p}_ffn_fc2')
    r = qdense(h, D_MODEL, f'{p}_w_resid')                 # diagonal Dense == w_resid * h
    return Add(name=f'{p}_res2')([f, r])


def build_model():
    inp = tf.keras.Input(batch_size=BATCH, shape=(SEQ_LEN, D_MODEL), name='inp')
    x = QActivation(AQ, name='inp_q')(inp)
    y = particle_block(x, 0)
    return Model(inp, y, name='part_1enc')


def init_inference_weights(model):
    """Make the rewrites concrete: c_attn fold into out_proj, diagonal w_resid."""
    c_attn = np.random.uniform(0.5, 1.0, NUM_HEADS).astype(np.float32)
    scale = np.repeat(c_attn, D_MODEL // NUM_HEADS)
    proj = model.get_layer('enc0_attn_proj')
    w, b = proj.get_weights()
    proj.set_weights([w * scale[None, :], b * scale])
    wr = model.get_layer('enc0_w_resid')
    _, b = wr.get_weights()
    wr.set_weights([np.diag(np.random.uniform(0.5, 1.0, D_MODEL)).astype(np.float32), np.zeros_like(b)])
    if WQ_FOLD != 1.0:
        wq = model.get_layer('enc0_attn_q')
        wq.set_weights([w * WQ_FOLD for w in wq.get_weights()])


model = build_model()
init_inference_weights(model)
model.compile(optimizer=Adam(1e-3), loss='mse')
model.summary()
plot_model(model, to_file=PROJECT_NAME + '.png', show_shapes=True, show_layer_names=True, rankdir='TB')
model.save(PROJECT_NAME + '.h5')

# ---- Inference (host side of the pipeline) ----
def host_embedding(raw):
    """BN(17) -> 3 x [LN, Dense, GELU]; random weights stand in for the checkpoint."""
    x = (raw - raw.mean(axis=1, keepdims=True)) / (raw.std(axis=1, keepdims=True) + 1e-3)
    for width in EMBED_WIDTHS:
        x = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 2**-10)
        x = x @ np.random.uniform(-1, 1, (x.shape[-1], width)).astype(np.float32) / np.sqrt(x.shape[-1])
        x = 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x**3)))
    return x


raw = np.random.uniform(-1, 1, size=(BATCH, SEQ_VALID, N_FEATURES)).astype(np.float32)
particles = np.zeros((BATCH, SEQ_LEN, D_MODEL), np.float32)                            # pad rows stay zero
particles[:, :SEQ_VALID] = host_embedding(raw)
encoded = model.predict(particles)                     # (BATCH, SEQ_LEN, D_MODEL) -> host class blocks
print('particle-block output:', encoded.shape)

# ── HLS config ──
cfg = hls4ml.utils.config_from_keras_model(model, granularity='name')
INT8 = 'fixed<8,3,RND_CONV,SAT,0>'
HCCS = {'B': min(200, 32767 // SEQ_LEN), 'S': 1, 'Dmax': 100}   # calibrate on real data


def _pin(name, prec):
    if name in cfg['LayerName']:
        cfg['LayerName'][name].setdefault('Precision', {})['result'] = prec


def _ln_min_cas_num(rows, feat, elem_bytes=1, bank_bytes=16384, max_cas=8):
    """Smallest AIE LayerNorm cas_num whose per-core row slice fits one 16 KB bank."""
    for d in range(1, max_cas + 1):
        if rows % d == 0 and (rows // d) * feat * elem_bytes <= bank_bytes:
            return d
    raise ValueError(f'LayerNorm rows={rows} feat={feat} does not fit a bank on {max_cas} cores.')


PL_SOFTMAX = {'enc0_attn_softmax'}
PL_GELU = {'enc0_ffn_gelu'}
PL_LAYERNORM = {'enc0_ln_post_attn', 'enc0_ln_ffn'}     # the others follow a PL GELU

for nm in ('q', 'k', 'v'):
    _pin(f'enc0_attn_{nm}', INT8)
    _pin(f'enc0_attn_{nm}_linear', INT8)

LN_WIDTH = {'enc0_ln_attn': D_MODEL, 'enc0_ln_post_attn': D_MODEL,
            'enc0_ln_ffn': D_MODEL, 'enc0_ln_ffn_inner': FFN_HIDDEN}

for name in list(cfg['LayerName']):
    lc = cfg['LayerName'][name]
    if name.endswith('_attn_softmax'):
        lc.update({'approximation': 'hccs', 'hccs': dict(HCCS)})
        lc['cols_valid'] = SEQ_VALID
        if name in PL_SOFTMAX:
            lc['run_on'] = 'pl'
    elif name in LN_WIDTH:
        _pin(name, INT8)                       # int8 LN so epsilon 2**-10 is representable
        if name in PL_LAYERNORM:
            lc['run_on'] = 'pl'
        else:
            lc['cas_num'] = _ln_min_cas_num(SEQ_LEN, LN_WIDTH[name])
            lc['cas_length'] = 1
    elif name in PL_GELU:
        _pin(name, INT8)                       # a PL cut streams one element width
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
