"""Paper Table 4: JetFormer-JetClass (JetFormer paper), the attention softmax on the PL, the rest on the AIE.

    python real_jetformer_jetclass.py [--qkv NxL] [--proj NxL] [--bn NxL] [--fc1 NxL] [--fc2 NxL] [--av NxL] [--sm-rf R]

--qkv ... --av, --bn AIEs of the Q/K/V projections (each), the output projection,
                     the feed-forward BN (a diagonal Dense),
                     the two feed-forward layers and AV (per head), the same in every encoder block, as cascade
                     number x cascade length (e.g. 2x1). Left out: the compiler's choice.
                     --fc1 left out gets cascade number 4, as in the original script.
--sm-rf              reuse factor of the softmax on the PL; left out: 16, as in the original script (1 would
                     need 2,560 DSPs, more than the VEK280's 1,312).

Model: transformer/JetFormer_JetClass/JetFormer_JetClass.py from git 38c94b0^, random weights. 1 encoder block is
built, as in that script (the paper's network has 10). The host does the particle embedding and the CLS prepend (the
model takes the embedded tokens, token 0 = CLS), and takes row 0 of the output and the log of the probabilities.
Note: the PL softmax ignores `cols_valid`, so the padded keys take softmax mass (an AIE softmax would be exact).

Run (build, then the board run; table4.sh runs both commands):
    unset LD_LIBRARY_PATH
    source /mnt/vault1/kmhatre/workspace/aie4ml_advent/env_source_nogit.sh advent_vek_2025_2
    source /mnt/vault1/kmhatre/workspace/aie4ml_advent/venv/bin/activate
    cd /mnt/vault1/kmhatre/workspace/aie4ml_advent/isfpga_exp/real_networks
    python real_jetformer_jetclass.py > jetformer_jetclass.log 2>&1
    python ../../scripts/hw_deploy.py jetformer_jetclass/proj/output/sd_card 5000 \
        --out-dir jetformer_jetclass --timeout 120 >> jetformer_jetclass.log 2>&1

Results in jetformer_jetclass[_<option>-<value> ...]/ next to this script:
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
from tensorflow.keras.layers import Add, Permute, Reshape, Softmax
from tensorflow.keras.optimizers import Adam

# the repo's attention matrix product layer (QK^T and AV), and its hls4ml parser
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'transformer'))
from aie_transformer_ext import QMatMul, register_aie_transformer_extensions  # noqa: E402

register_aie_transformer_extensions()

# Seeds Python's random, numpy and TensorFlow together, so every run gets the same weights. The tutorials' two lines
# (np.random.seed + tf.random.set_seed) are not enough: Keras draws its starting weights from Python's random.
tf.keras.utils.set_random_seed(42)

NAME = 'jetformer_jetclass'

# ── Paper hyper-parameters ──
PAPER_DEPTH = 10         # encoder blocks in the paper
NUM_ENCODERS = 1         # built here, as in the original script
SEQ_VALID = 129          # 128 particles + CLS
D_MODEL = 128
NUM_HEADS = 8
KEY_DIM = 16
FFN_HIDDEN = 256         # 2x
NUM_CLASSES = 10


def align(n, a):
    return -(-n // a) * a


# ── Physical (padded) shapes ──
SEQ_LEN = align(SEQ_VALID, 32)   # 129 -> 160 (see the FFN cas_num note in the HLS config)
HEAD_DIM = align(KEY_DIM, 16)
OUT_LANES = align(NUM_CLASSES, 32)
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
    'bn': (('ffn_bn',), 'feed-forward BN (diagonal Dense)'),
    'fc1': (('ffn_fc1',), 'first feed-forward layer'),
    'fc2': (('ffn_fc2',), 'second feed-forward layer'),
    'av': (('attn_av',), 'AV product, per head'),
}
parser = argparse.ArgumentParser(description=f'Table 4: {NAME}, softmax on the PL, with the parallelism as options.')
LEFT_OUT = {'fc1': 'cascade number 4, as in the original script'}   # what an option left out gives
COMPILER = "the compiler's choice"
for opt, (_, what) in CASCADE_LAYERS.items():
    parser.add_argument(f'--{opt}', type=cascade, metavar='NxL',
                        help=f"AIEs of the {what} in every encoder block, cascade number x length "
                             f"(left out: {LEFT_OUT.get(opt, COMPILER)})")
parser.add_argument('--sm-rf', type=int, default=16,
                    help='reuse factor of the attention softmax on the PL (default 16)')
args = parser.parse_args()
CASCADES = {opt: getattr(args, opt) for opt in CASCADE_LAYERS if getattr(args, opt) is not None}

PROJECT_NAME = NAME + ''.join(f'_{opt}-{n}x{l}' for opt, (n, l) in CASCADES.items()) + \
    (f'_sm-{args.sm_rf}' if args.sm_rf != 16 else '')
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


def qdense(x, units, name, relu=False):
    """QDense + output quantizer (ReLU fuses into the Dense on the AIE). The bias starts at zero: the paper layers
    without a bias keep it at zero, which is exact (the AIE Dense lowering always expects a bias tensor)."""
    x = QDense(units, name=name, kernel_quantizer=KQ, bias_quantizer=BQ, bias_initializer='zeros')(x)
    return QActivation(quantized_relu(8, 0) if relu else AQ, name=f'{name}_act')(x)


def attention_scale(key_dim):
    """(matmul scale, factor folded into W_q). The fused matmul scale must be 2^-k."""
    s = 1.0 / np.sqrt(key_dim)
    return (s, 1.0) if float(np.log2(s)).is_integer() else (1.0, s)


QK_SCALE, WQ_FOLD = attention_scale(KEY_DIM)


def multi_head_attention(x, prefix):
    """MHA with the (folded) BN on its input. Q/K/V carry the BN-fold bias."""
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
    return qdense(c, D_MODEL, f'{prefix}_proj')                       # out_bias=True


def encoder_block(x, idx):
    p = f'enc{idx}'
    a = multi_head_attention(x, prefix=f'{p}_attn')                  # BN(x) folded into Q/K/V
    h = Add(name=f'{p}_res1')([x, a])
    f = qdense(h, D_MODEL, f'{p}_ffn_bn', relu=True)                 # ReLU(BN(h)) as diagonal Dense
    f = qdense(f, FFN_HIDDEN, f'{p}_ffn_fc1', relu=True)             # ReLU(BN(Dense256)), BN folded
    f = qdense(f, D_MODEL, f'{p}_ffn_fc2')                           # no bias in the paper (kept at zero)
    return Add(name=f'{p}_res2')([h, f])


def build_model():
    inp = tf.keras.Input(batch_size=BATCH, shape=(SEQ_LEN, D_MODEL), name='inp')
    x = QActivation(AQ, name='embed_q')(inp)
    for i in range(NUM_ENCODERS):
        x = encoder_block(x, i)
    # Head over every token (a single-token slice strands cascade ports on the AIE); the host keeps row 0. The head
    # BN is folded into this Dense.
    x = QDense(OUT_LANES, name='head', kernel_quantizer=KQ, bias_quantizer=BQ)(x)
    x = QActivation(SCQ, name='head_act')(x)
    out = Softmax(axis=-1, name='out_softmax')(x)
    return Model(inp, out, name=f'jetformer_{NUM_ENCODERS}enc')


def init_inference_weights(model):
    """Make the rewrites concrete: diagonal BN affine, 1/sqrt(d) fold into W_q."""
    for i in range(NUM_ENCODERS):
        bn = model.get_layer(f'enc{i}_ffn_bn')
        _, b = bn.get_weights()
        bn.set_weights([np.diag(np.random.uniform(0.5, 1.0, D_MODEL)).astype(np.float32), b])
        if WQ_FOLD != 1.0:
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
UINT8_PROB = 'ufixed<8,0,RND_CONV,SAT,0>'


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
    if name.endswith('_attn_softmax'):   # every attention softmax, on the PL (one PL kernel per head)
        lc.update({'approximation': 'hccs', 'hccs': hccs(SEQ_LEN)})
        lc['cols_valid'] = SEQ_VALID
        lc['run_on'] = 'pl'
        # hls4ml ReuseFactor of each per-head PL softmax (multipliers = SEQ_LEN / RF). RF=1 is fully parallel:
        # 320 DSP per head, 8 heads = 2560 > the VEK280's 1312. RF=16 (the board-verified transformer setting) needs
        # ~1/16.
        lc['pl_reuse_factor'] = args.sm_rf
    elif name.endswith(('_res1', '_res2')):
        _pin(name, INT8)                 # residual Add: lhs/rhs/output share int8 storage
    elif name.endswith('_ffn_fc1'):
        # Split the 256-wide FFN hidden layer 4 ways (64 each). The resolver's default split pads it to 288, and fc2
        # then cannot tile its K axis exactly over that buffer ("no valid parallelism fits tile memory"). 8 ways runs
        # out of memtiles. An --fc1 option replaces this below.
        lc['cas_num'] = 4
    elif name == 'out_softmax':          # the output softmax, on the AIE
        lc.update({'approximation': 'hccs', 'hccs': hccs(OUT_LANES)})
        lc['cols_valid'] = NUM_CLASSES
        _pin(name, UINT8_PROB)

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
