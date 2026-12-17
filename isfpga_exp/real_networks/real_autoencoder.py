"""Paper Table 4: Autoencoder, all on the AIE.

    python real_autoencoder.py [--fc0 NxL] ... [--fc8 NxL]

--fc0 ... --fc8   AIEs per Dense layer, cascade number x cascade length (e.g. 2x1); left out: the compiler's choice.

Model: 9 Dense layers 128 -> 128 -> 128 -> 128 -> 128 -> 8 -> 128 -> 128 -> 128 -> 128
(int8, ReLU between them), 8 rows per inference: the widths in Table I of Ma et al., FPL 2026. Random weights.

Run (build, then the board run; table4.sh runs both commands):
    unset LD_LIBRARY_PATH
    source /mnt/vault1/kmhatre/workspace/aie4ml_advent/env_source_nogit.sh advent_vek_2025_2
    source /mnt/vault1/kmhatre/workspace/aie4ml_advent/venv/bin/activate
    cd /mnt/vault1/kmhatre/workspace/aie4ml_advent/isfpga_exp/real_networks
    python real_autoencoder.py > autoencoder.log 2>&1
    python ../../scripts/hw_deploy.py autoencoder/proj/output/sd_card 5000 \
        --out-dir autoencoder --timeout 120 >> autoencoder.log 2>&1

Results in autoencoder[_<option>-<value> ...]/ next to this script:
proj/ is the design, hwrun_<time>.log the board run ("round trip" = latency, "us/iter" = interval).
"""
import argparse
import os

import hls4ml
import tensorflow as tf
from qkeras import QActivation, QDense, quantized_bits, quantized_relu
from tensorflow.keras import Model
from tensorflow.keras.optimizers import Adam

# Seeds Python's random, numpy and TensorFlow together, so every run gets the same weights. The tutorials' two lines
# (np.random.seed + tf.random.set_seed) are not enough: Keras draws its starting weights from Python's random.
tf.keras.utils.set_random_seed(42)

DIMS = [128, 128, 128, 128, 128, 8, 128, 128, 128, 128]   # the input, then the output width of each Dense layer
LAYERS = len(DIMS) - 1
BATCH = 8            # rows per inference
ITERS = 4
PLATFORM = 'xilinx_vek280_base_202520_1'


# ── Parallelism options ──
def cascade(text):
    """'2x1' -> (2, 1): cascade number x cascade length."""
    num, length = text.lower().split('x')
    return int(num), int(length)


parser = argparse.ArgumentParser(
    description='Table 4: Autoencoder, everything on the AIE, with the parallelism as options.')
for i in range(LAYERS):
    parser.add_argument(f'--fc{i}', type=cascade, metavar='NxL',
                        help=f"AIEs of Dense layer fc{i} ({DIMS[i]} -> {DIMS[i + 1]}), cascade number x length "
                             "(left out: the compiler's choice)")
args = parser.parse_args()
CASCADES = {f'fc{i}': getattr(args, f'fc{i}') for i in range(LAYERS) if getattr(args, f'fc{i}') is not None}

PROJECT_NAME = 'autoencoder' + ''.join(f'_{layer}-{n}x{l}' for layer, (n, l) in CASCADES.items())
print(PROJECT_NAME)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), PROJECT_NAME)
os.makedirs(OUT, exist_ok=True)
os.chdir(OUT)   # everything below is written into OUT, with relative paths as in the tutorials


def build_model():
    inp = tf.keras.Input(batch_size=BATCH, shape=(DIMS[0],), name='inp')
    x = QActivation(quantized_bits(8, 2), name='inp_q')(inp)
    for i in range(LAYERS):
        x = QDense(DIMS[i + 1], kernel_quantizer=quantized_bits(8, 0, alpha=1),
                   bias_quantizer=quantized_bits(8, 2, alpha=1), name=f'fc{i}')(x)
        # ReLU between the layers; the last one is the network output
        x = QActivation(quantized_relu(8, 2) if i < LAYERS - 1 else quantized_bits(8, 2), name=f'fc{i}_q')(x)
    return Model(inp, x, name='autoencoder')


model = build_model()
model.compile(optimizer=Adam(1e-3), loss='mse')
model.summary()
model.save('model.h5')

# ── HLS config ──
cfg = hls4ml.utils.config_from_keras_model(model, granularity='name')
for i in range(LAYERS):
    cfg['LayerName'][f'fc{i}']['Precision']['result'] = 'fixed<8,3,RND_CONV,SAT,0>'
    cfg['LayerName'][f'fc{i}_linear']['Precision']['result'] = 'fixed<8,3,RND_CONV,SAT,0>'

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
    target='hardware',
    pl_memory='uram',
    enable_pl_timing=True,
    pl_data_mover_mode='memory_stream',
)

# tutorial_3 also calls aie_model.compile() (x86 simulator); not needed for the board, so left out.
# make all: AIE compile, HLS of the PL data movers, link, host program, SD card
aie_model.build()
