"""Paper Figure 6: a 20-layer MLP (Dense 64 -> 64, int8), half of its layers on the PL, with 1 to 18 AIE-PL crossings.

    python crossing_mlp.py <cores> <crossings>

cores       1 or 4: AIEs per Dense layer, the two lines of the figure (1 and 8 rows per inference).
crossings   1, 2, 4, ... 18: AIE-PL crossings. Which layers go to the PL is in ROWS_HALF.
"""
import argparse
import os

import hls4ml
import tensorflow as tf
from qkeras import QActivation, QDense, quantized_bits, quantized_relu
from tensorflow.keras import Model
from tensorflow.keras.optimizers import Adam

# Seeds Python's random, numpy and TensorFlow together, so every run gets the same weights
tf.keras.utils.set_random_seed(42)

WIDTH = 64
LAYERS = 20

# One token per Dense layer
ROWS_HALF = {
    1: {
        1:  'A A A A A A A A A A P P P P P P P P P P',
        2:  'A A A A A P P P P P P P P P P A A A A A',
        4:  'A A A A P P P P P A A A P P P P P A A A',
        6:  'A A A P P P P A A A P P P A A P P P A A',
        8:  'A A P P P A A P P P A A P P A A P P A A',
        10: 'A A P P A A P P A A P P A A P P A P P A',
        12: 'A A P P A A P P A A P P A P P A P A P A',
        14: 'A A P P A A P P A P P A P A P A P A P A',
        16: 'A A P P A P P A P A P A P A P A P A P A',
        18: 'A P P A P A P A P A P A P A P A P A P A',
    },
    4: {
        1:  '1x4 4x1 4x1 4x1 4x1 4x1 4x1 4x1 4x1 4x1 P   P   P   P   P   P   P   P   P   P',
        2:  '1x4 4x1 4x1 4x1 4x1 P   P   P   P   P   P   P   P   P   P   1x4 4x1 4x1 4x1 4x1',
        4:  '1x4 4x1 4x1 4x1 P   P   P   P   P   1x4 4x1 4x1 P   P   P   P   P   1x4 4x1 4x1',
        6:  '1x4 4x1 4x1 P   P   P   P   1x4 4x1 4x1 P   P   P   1x4 4x1 P   P   P   1x4 4x1',
        8:  '1x4 4x1 P   P   P   1x4 4x1 P   P   P   1x4 4x1 P   P   1x4 4x1 P   P   1x4 4x1',
        10: '1x4 4x1 P   P   1x4 4x1 P   P   1x4 4x1 P   P   1x4 4x1 P   P   4x4 P   P   4x4',
        12: '1x4 4x1 P   P   1x4 4x1 P   P   1x4 4x1 P   P   4x4 P   P   4x4 P   4x4 P   4x4',
        14: '1x4 4x1 P   P   1x4 4x1 P   P   4x4 P   P   4x4 P   4x4 P   4x4 P   4x4 P   4x4',
        16: '1x4 4x1 P   P   4x4 P   P   4x4 P   4x4 P   4x4 P   4x4 P   4x4 P   4x4 P   4x4',
        18: '4x4 P   P   4x4 P   4x4 P   4x4 P   4x4 P   4x4 P   4x4 P   4x4 P   4x4 P   4x4',
    },
}
BATCH = {1: 1, 4: 8}           # rows per inference
PL_REUSE_FACTOR = {1: 32, 4: 128}

# ── Options ──
parser = argparse.ArgumentParser(description='Figure 6: the 20-layer MLP, one line and number of crossings per run.')
parser.add_argument('cores', type=int, choices=ROWS_HALF, help='AIEs per Dense layer: 1 or 4')
parser.add_argument('crossings', type=int, choices=ROWS_HALF[1], help='AIE-PL crossings: 1, 2, 4, ... 18')
args = parser.parse_args()
LAYOUT = ROWS_HALF[args.cores][args.crossings].split()
ON_PL = [where == 'P' for where in LAYOUT]
assert len(LAYOUT) == LAYERS and sum(ON_PL) == LAYERS // 2 and not ON_PL[0]
assert sum(a != b for a, b in zip(ON_PL, ON_PL[1:])) == args.crossings

ITERS = 4
PLATFORM = 'xilinx_vek280_base_202520_1'

PROJECT_NAME = f'crossing_mlp_half_c{args.cores}_x{args.crossings:02d}'
print(PROJECT_NAME)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), PROJECT_NAME)
os.makedirs(OUT, exist_ok=True)
os.chdir(OUT)   


def build_model():
    inp = tf.keras.Input(batch_size=BATCH[args.cores], shape=(WIDTH,), name='inp')
    x = QActivation(quantized_bits(8, 2), name='inp_q')(inp)
    for i in range(LAYERS):
        x = QDense(WIDTH, kernel_quantizer=quantized_bits(8, 0, alpha=1),
                   bias_quantizer=quantized_bits(8, 2, alpha=1), name=f'fc{i}')(x)
        # ReLU after every layer but the last
        x = QActivation(quantized_relu(8, 2) if i < LAYERS - 1 else quantized_bits(8, 2), name=f'fc{i}_q')(x)
    return Model(inp, x, name='mlp_x20_w64')


model = build_model()
model.compile(optimizer=Adam(1e-3), loss='mse')
model.summary()
model.save('model.h5')

# ── HLS config ──
cfg = hls4ml.utils.config_from_keras_model(model, granularity='name')
for i, where in enumerate(LAYOUT):
    cfg['LayerName'][f'fc{i}']['Precision']['result'] = 'fixed<8,3,RND_CONV,SAT,0>'
    cfg['LayerName'][f'fc{i}_linear']['Precision']['result'] = 'fixed<8,3,RND_CONV,SAT,0>'
    if where == 'P':
        cfg['LayerName'][f'fc{i}']['run_on'] = 'pl'
        cfg['LayerName'][f'fc{i}']['pl_reuse_factor'] = PL_REUSE_FACTOR[args.cores]
    elif where != 'A':
        num, length = where.split('x')
        cfg['LayerName'][f'fc{i}'].update(cas_num=int(num), cas_length=int(length))

aie_model = hls4ml.converters.convert_from_keras_model(
    model,
    hls_config=cfg,
    output_dir='proj',
    backend='aie',
    project_name='proj',
    batch_size=BATCH[args.cores],
    iterations=ITERS,
    part=PLATFORM,
    target='hardware',
    pl_memory='uram',
    enable_pl_timing=True,
    pl_data_mover_mode='memory_stream',
)

# make all: AIE compile, HLS of the PL kernels, link, host program, SD card
aie_model.build()
