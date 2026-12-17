"""Paper Table 4: JSC-M, the MLP jet-substructure classifier, all on the AIE.

    python real_jsc_m.py [--fc0 NxL] [--fc1 NxL] [--fc2 NxL] [--fc3 NxL] [--logits NxL]

--fc0 ... --logits   AIEs per Dense layer, cascade number x cascade length (e.g. 2x1); left out: the compiler's choice.

Model: transformer/JSC_M/JSC_M.py from git 38c94b0^, random weights, batch 1. The host flattens 64 particles x 16
features into 1024 values; Dense 64, 32, 32, 32 (ReLU), Dense 5 (padded to 64 lanes), softmax over the 5 classes.

Run (build, then the board run; table4.sh runs both commands):
    unset LD_LIBRARY_PATH
    source /mnt/vault1/kmhatre/workspace/aie4ml_advent/env_source_nogit.sh advent_vek_2025_2
    source /mnt/vault1/kmhatre/workspace/aie4ml_advent/venv/bin/activate
    cd /mnt/vault1/kmhatre/workspace/aie4ml_advent/isfpga_exp/real_networks
    python real_jsc_m.py > jsc_m.log 2>&1
    python ../../scripts/hw_deploy.py jsc_m/proj/output/sd_card 5000 \
        --out-dir jsc_m --timeout 120 >> jsc_m.log 2>&1

Results in jsc_m[_<option>-<value> ...]/ next to this script:
proj/ is the design, hwrun_<time>.log the board run ("round trip" = latency, "us/iter" = interval).
"""
import argparse
import os

import hls4ml
import tensorflow as tf
from qkeras import QActivation, QDense, quantized_bits, quantized_relu
from tensorflow.keras import Model
from tensorflow.keras.layers import Softmax
from tensorflow.keras.optimizers import Adam

# Seeds Python's random, numpy and TensorFlow together, so every run gets the same weights. The tutorials' two lines
# (np.random.seed + tf.random.set_seed) are not enough: Keras draws its starting weights from Python's random.
tf.keras.utils.set_random_seed(42)

N_PARTICLES = 64
N_FEATURES = 16
HIDDEN = [64, 32, 32, 32]   # ReLU hidden layers
NUM_CLASSES = 5
OUT_LANES = 64              # NUM_CLASSES padded: one output row must fill a 64-byte stream word
BATCH = 1
ITERS = 4
PLATFORM = 'xilinx_vek280_base_202520_1'


# ── Parallelism options ──
def cascade(text):
    """'2x1' -> (2, 1): cascade number x cascade length."""
    num, length = text.lower().split('x')
    return int(num), int(length)


LAYERS = [f'fc{i}' for i in range(len(HIDDEN))] + ['logits']
parser = argparse.ArgumentParser(description='Table 4: JSC-M, everything on the AIE, with the parallelism as options.')
for layer in LAYERS:
    parser.add_argument(f'--{layer}', type=cascade, metavar='NxL',
                        help=f"AIEs of Dense layer {layer}, cascade number x length (left out: the compiler's choice)")
args = parser.parse_args()
CASCADES = {layer: getattr(args, layer) for layer in LAYERS if getattr(args, layer) is not None}

PROJECT_NAME = 'jsc_m' + ''.join(f'_{layer}-{n}x{l}' for layer, (n, l) in CASCADES.items())
print(PROJECT_NAME)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), PROJECT_NAME)
os.makedirs(OUT, exist_ok=True)
os.chdir(OUT)   # everything below is written into OUT, with relative paths as in the tutorials

KQ = quantized_bits(8, 0, alpha=1)   # kernels, [-1, 1)
BQ = quantized_bits(8, 2, alpha=1)   # biases, [-4, 4)
AQ = quantized_bits(8, 2)            # activations, [-4, 4)
SCQ = quantized_bits(8, 4)           # logits, [-16, 16)


def qdense(x, units, name, relu=True, out_q=AQ):
    """QDense + output quantizer (ReLU fuses into the Dense on the AIE)."""
    x = QDense(units, name=name, kernel_quantizer=KQ, bias_quantizer=BQ)(x)
    return QActivation(quantized_relu(8, 0) if relu else out_q, name=f'{name}_act')(x)


def build_model():
    # the host flattens the (N_PARTICLES, N_FEATURES) jet row-major into one vector, so the model input is flat
    inp = tf.keras.Input(batch_size=BATCH, shape=(N_PARTICLES * N_FEATURES,), name='inp')
    x = QActivation(AQ, name='inp_q')(inp)
    for i, units in enumerate(HIDDEN):
        x = qdense(x, units, f'fc{i}')
    x = qdense(x, OUT_LANES, 'logits', relu=False, out_q=SCQ)
    out = Softmax(axis=-1, name='out_softmax')(x)
    return Model(inp, out, name='JSC_M')


model = build_model()
model.compile(optimizer=Adam(1e-3), loss='mse')
model.summary()
model.save('model.h5')

# ── HLS config ──
cfg = hls4ml.utils.config_from_keras_model(model, granularity='name')

# the HCCS softmax (an integer stand-in for the exponential) over the 64 lanes, of which 5 are real classes;
# B = min(200, 32767 // 64)
out_sm = cfg['LayerName']['out_softmax']
out_sm.update({'approximation': 'hccs', 'hccs': {'B': min(200, 32767 // OUT_LANES), 'S': 1, 'Dmax': 100}})
out_sm['cols_valid'] = NUM_CLASSES
out_sm.setdefault('Precision', {})['result'] = 'ufixed<8,0,RND_CONV,SAT,0>'

# the AIEs per layer, from the options
for layer, (num, length) in CASCADES.items():
    cfg['LayerName'][layer].update(cas_num=num, cas_length=length)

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
# make all: AIE compile, HLS of the PL data movers, link, host program, SD card
aie_model.build()
