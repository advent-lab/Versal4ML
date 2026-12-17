"""Paper Table 4: Gravitational-wave transformer (Jiang 2025), the attention softmax and both LayerNorms on the PL, the
rest on the AIE.

    python real_gravitational_wave.py [--qkv NxL] [--proj NxL] [--fc1 NxL] [--fc2 NxL] [--av NxL] [--sm-rf R]
                                      [--ln-rf R]

--qkv ... --av       AIEs of the Q/K/V projections (each), the output projection,
                     the two feed-forward layers and AV (per head), the same in every encoder block, as cascade
                     number x cascade length (e.g. 2x1). Left out: the compiler's choice.
                     Q/K/V and FC1 need cascade length 1 (they read from a LayerNorm on the PL).
--sm-rf, --ln-rf     reuse factor of the softmax / of the LayerNorms on the PL; left out: the compiler's default.

Model: transformer/Gravitational_wave/Gravitational_wave.py from git 38c94b0^, random weights. 3 encoder blocks are
built, one more than the paper's network, as in that script. The sigmoid runs on the host (the model returns the logit).
Note: the PL softmax ignores `cols_valid`, so the padded keys take softmax mass (an AIE softmax would be exact).

Run (build, then the board run; table4.sh runs both commands):
    unset LD_LIBRARY_PATH
    source /mnt/vault1/kmhatre/workspace/aie4ml_advent/env_source_nogit.sh advent_vek_2025_2
    source /mnt/vault1/kmhatre/workspace/aie4ml_advent/venv/bin/activate
    cd /mnt/vault1/kmhatre/workspace/aie4ml_advent/isfpga_exp/real_networks
    python real_gravitational_wave.py > gravitational_wave.log 2>&1
    python ../../scripts/hw_deploy.py gravitational_wave/proj/output/sd_card 5000 \
        --out-dir gravitational_wave --timeout 120 >> gravitational_wave.log 2>&1

Results in gravitational_wave[_<option>-<value> ...]/ next to this script:
proj/ is the design, hwrun_<time>.log the board run ("round trip" = latency, "us/iter" = interval).
"""
import argparse
import os
import sys

import hls4ml
import numpy as np
import tensorflow as tf
from qkeras import QActivation, QDense, quantized_bits, quantized_relu
from tensorflow.keras import Model
from tensorflow.keras.layers import Add, LayerNormalization, Permute, Reshape, Softmax
from tensorflow.keras.optimizers import Adam

# the repo's attention matrix product layer (QK^T and AV), and its hls4ml parser
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'transformer'))
from aie_transformer_ext import QMatMul, register_aie_transformer_extensions  # noqa: E402

register_aie_transformer_extensions()

# Seeds Python's random, numpy and TensorFlow together, so every run gets the same weights. The tutorials' two lines
# (np.random.seed + tf.random.set_seed) are not enough: Keras draws its starting weights from Python's random.
tf.keras.utils.set_random_seed(42)

# ── Paper hyper-parameters ──
PAPER_DEPTH = 2          # encoder blocks in the paper
NUM_ENCODERS = 3         # built here (deliberately deeper than the paper), as in the original script
SEQ_VALID = 100
D_MODEL = 2
ATTN_WIDTH = 32          # H * key_dim ("inner width 32")
NUM_HEADS = 2            # ASSUMED (not stated)
KEY_DIM = ATTN_WIDTH // NUM_HEADS
FFN_HIDDEN = 16          # ASSUMED F1 (not stated)
HEAD_WIDTHS = [32, 16]   # ASSUMED widths of the 2 head Dense layers (not stated)


def align(n, a):
    return -(-n // a) * a


# ── Physical (padded) shapes ──
SEQ_LEN = align(SEQ_VALID, 16)
D_PAD = align(D_MODEL, 16)          # PL LayerNorm rows must fill a 16-lane stream beat
HEAD_DIM = align(KEY_DIM, 16)
OUT_LANES = 16                      # Dense(1) padded to one 16-byte output word per row
BATCH = 1
ITERS = 4
PLATFORM = 'xilinx_vek280_base_202520_1'


# ── Parallelism options ──
def cascade(text):
    """'2x1' -> (2, 1): cascade number x cascade length."""
    num, length = text.lower().split('x')
    return int(num), int(length)


# option -> the layer it sets in every encoder block, and what it is
CASCADE_LAYERS = {
    'qkv': (('attn_q', 'attn_k', 'attn_v'), 'Q/K/V projections, each'),
    'proj': (('attn_proj',), 'attention output projection'),
    'fc1': (('ffn_fc1',), 'first feed-forward layer'),
    'fc2': (('ffn_fc2',), 'second feed-forward layer'),
    'av': (('attn_av',), 'AV product, per head'),
}
parser = argparse.ArgumentParser(
    description='Table 4: Gravitational wave, softmax and LayerNorms on the PL, with the parallelism as options.')
for opt, (_, what) in CASCADE_LAYERS.items():
    parser.add_argument(f'--{opt}', type=cascade, metavar='NxL',
                        help=f"AIEs of the {what} in every encoder block, cascade number x length "
                             "(left out: the compiler's choice)")
parser.add_argument('--sm-rf', type=int, help="reuse factor of the attention softmax on the PL "
                                              "(left out: the compiler's default)")
parser.add_argument('--ln-rf', type=int, help="reuse factor of the LayerNorms on the PL "
                                              "(left out: the compiler's default)")
args = parser.parse_args()
CASCADES = {opt: getattr(args, opt) for opt in CASCADE_LAYERS if getattr(args, opt) is not None}
for opt in ('qkv', 'fc1'):
    assert opt not in CASCADES or CASCADES[opt][1] == 1, \
        f'--{opt}: cascade length must be 1 (it reads from a LayerNorm on the PL)'

PROJECT_NAME = 'gravitational_wave' + ''.join(f'_{opt}-{n}x{l}' for opt, (n, l) in CASCADES.items()) + \
    (f'_sm-{args.sm_rf}' if args.sm_rf is not None else '') + (f'_ln-{args.ln_rf}' if args.ln_rf is not None else '')
print(PROJECT_NAME)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), PROJECT_NAME)
os.makedirs(OUT, exist_ok=True)
os.chdir(OUT)   # everything below is written into OUT, with relative paths as in the tutorials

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


def layer_norm(x, name):
    return LayerNormalization(epsilon=2**-10, name=name)(x)


def encoder_block(x, idx):
    p = f'enc{idx}'
    h = Add(name=f'{p}_res1')([x, multi_head_attention(x, prefix=f'{p}_attn')])
    h = layer_norm(h, f'{p}_ln1')
    f = qdense(h, FFN_HIDDEN, f'{p}_ffn_fc1', relu=True)
    f = qdense(f, D_PAD, f'{p}_ffn_fc2')                  # Dense(2), tiled to D_PAD lanes
    y = Add(name=f'{p}_res2')([h, f])
    return layer_norm(y, f'{p}_ln2')


def build_model():
    inp = tf.keras.Input(batch_size=BATCH, shape=(SEQ_LEN, D_PAD), name='inp')
    x = QActivation(AQ, name='inp_q')(inp)
    for i in range(NUM_ENCODERS):
        x = encoder_block(x, i)
    for i, width in enumerate(HEAD_WIDTHS):               # per time step, as in the paper table
        x = qdense(x, width, f'head_fc{i}', relu=True)
    out = qdense(x, OUT_LANES, 'head_out', out_q=SCQ)     # logit in lane 0; sigmoid on host
    return Model(inp, out, name=f'gw_{NUM_ENCODERS}enc')


def init_inference_weights(model):
    if WQ_FOLD != 1.0:
        for i in range(NUM_ENCODERS):
            wq = model.get_layer(f'enc{i}_attn_q')
            wq.set_weights([w * WQ_FOLD for w in wq.get_weights()])


model = build_model()
init_inference_weights(model)
model.compile(optimizer=Adam(1e-3), loss='mse')
model.summary()
model.save('model.h5')

# ── HLS config ──
cfg = hls4ml.utils.config_from_keras_model(model, granularity='name')
INT8 = 'fixed<8,3,RND_CONV,SAT,0>'


def hccs(cols):
    """HCCS integer-softmax knobs; needs cols*B <= 32767. Calibrate on real data."""
    return {'B': min(200, 32767 // cols), 'S': 1, 'Dmax': 100}


def _pin(name, prec):
    if name in cfg['LayerName']:
        cfg['LayerName'][name].setdefault('Precision', {})['result'] = prec


for i in range(NUM_ENCODERS):
    for nm in ('q', 'k', 'v'):
        _pin(f'enc{i}_attn_{nm}', INT8)
        _pin(f'enc{i}_attn_{nm}_linear', INT8)

for name in list(cfg['LayerName']):
    lc = cfg['LayerName'][name]
    if name.endswith('_attn_softmax'):   # every attention softmax, on the PL
        lc.update({'approximation': 'hccs', 'hccs': hccs(SEQ_LEN)})
        lc['cols_valid'] = SEQ_VALID
        lc['run_on'] = 'pl'
        if args.sm_rf is not None:
            lc['pl_reuse_factor'] = args.sm_rf
    elif name.endswith(('_res1', '_res2')):
        _pin(name, INT8)
    elif name.endswith(('_ln1', '_ln2')):   # both LayerNorms of every encoder block, on the PL
        _pin(name, INT8)                     # int8 LN; a PL cut streams one element width
        lc['run_on'] = 'pl'
        if args.ln_rf is not None:
            lc['pl_reuse_factor'] = args.ln_rf

# the AIEs per layer, from the options
for opt, (num, length) in CASCADES.items():
    for i in range(NUM_ENCODERS):
        for layer in CASCADE_LAYERS[opt][0]:
            cfg['LayerName'][f'enc{i}_{layer}'].update(cas_num=num, cas_length=length)

# ── AIE conversion ──
aie_model = hls4ml.converters.convert_from_keras_model(
    model,
    hls_config=cfg,
    output_dir='proj',
    backend='aie',
    project_name='proj',
    batch_size=BATCH,
    iterations=ITERS,
    part=PLATFORM,
    column_start=1,                  # 37 usable AIE columns instead of 31
    shared_buffer_num_buffers=1,     # halves the memory tiles' buffer-descriptor use
    trace_ir=True,                   # as in the original script: also writes the compiler's IR passes
    target='hardware',
    pl_memory='uram',
    enable_pl_timing=True,
    pl_data_mover_mode='memory_stream',
)

# tutorial_3 also calls aie_model.compile() (x86 simulator); not needed for the board, so left out.
# make all: AIE compile, HLS of the PL kernels, link, host program, SD card
aie_model.build()
