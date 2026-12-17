"""Paper Figure 5, the MLPs: 4 Dense layers and a softmax (int8, batch 1) at 9 sizes, 4.8K to 1.05M parameters.

    python scaling_mlp.py <size> <placement> [--rf R] [--sm-rf R] [--fc0 NxL] ... [--fc3 NxL]

size              5k 10k 25k 50k 100k 250k 500k 750k 1m (the layer widths are in SIZES).
placement         AAAAA = all on the AIE, AAAAP = the softmax on the PL, PPPPP = one PL kernel.
--rf              PPPPP: reuse factor of the kernel (default 64).
--sm-rf           reuse factor of the softmax on the PL (default 1).
--fc0 ... --fc3   AIEs per Dense layer, cascade number x cascade length (e.g. 1x4); left out: the compiler's choice.
                  With AAAAP, --fc3 needs cascade number 1.
"""
import argparse
import os

import hls4ml
import tensorflow as tf
from qkeras import QActivation, QDense, quantized_bits, quantized_relu
from tensorflow.keras import Model
from tensorflow.keras.layers import Softmax
from tensorflow.keras.optimizers import Adam

# Seeds Python's random, numpy and TensorFlow together, so every run gets the same weights
tf.keras.utils.set_random_seed(42)


SIZES = {
    '5k': [64, 32, 32, 16, 64],          #     4,752 parameters
    '10k': [64, 64, 32, 32, 64],         #     9,408
    '25k': [64, 128, 64, 64, 64],        #    24,896
    '50k': [64, 128, 128, 128, 64],      #    49,600
    '100k': [128, 256, 128, 128, 128],   #    98,944
    '250k': [256, 256, 256, 256, 256],   #   263,168
    '500k': [256, 512, 256, 512, 256],   #   525,824
    '750k': [256, 512, 512, 512, 256],   #   788,224
    '1m': [512, 512, 512, 512, 512],     # 1,050,624
}
LAYERS = 4


# ── Options ──
def cascade(text):
    """'1x4' -> (1, 4): cascade number x cascade length."""
    num, length = text.lower().split('x')
    return int(num), int(length)


parser = argparse.ArgumentParser(description='Figure 5: the MLPs, one size and placement per run.')
parser.add_argument('size', choices=SIZES)
parser.add_argument('placement', choices=('AAAAA', 'AAAAP', 'PPPPP'))
parser.add_argument('--rf', type=int, help='PPPPP: reuse factor of the kernel (default 64)')
parser.add_argument('--sm-rf', type=int, help='reuse factor of the softmax on the PL, AAAAP and PPPPP (default 1)')
for i in range(LAYERS):
    parser.add_argument(f'--fc{i}', type=cascade, metavar='NxL',
                        help=f"AIEs of Dense layer fc{i}, cascade number x length (left out: the compiler's choice)")
args = parser.parse_args()
ALL_PL = args.placement == 'PPPPP'
SOFTMAX_ON_PL = args.placement == 'AAAAP'
CASCADES = {f'fc{i}': getattr(args, f'fc{i}') for i in range(LAYERS) if getattr(args, f'fc{i}') is not None}
assert args.rf is None or ALL_PL, '--rf is for PPPPP only'
assert args.sm_rf is None or ALL_PL or SOFTMAX_ON_PL, '--sm-rf needs the softmax on the PL (AAAAP or PPPPP)'
assert not (CASCADES and ALL_PL), '--fc0 ... --fc3 are AIE options (not for PPPPP)'
assert not (SOFTMAX_ON_PL and 'fc3' in CASCADES and CASCADES['fc3'][0] != 1), \
    '--fc3: cascade number must be 1 (the softmax on the PL reads whole rows from one stream)'
REUSE_FACTOR = args.rf if args.rf is not None else 64
SM_REUSE_FACTOR = args.sm_rf if args.sm_rf is not None else 1

DIMS = SIZES[args.size]
OUT_WIDTH = DIMS[-1]
BATCH = 1
ITERS = 4
PLATFORM = 'xilinx_vek280_base_202520_1'

PROJECT_NAME = f'scaling_mlp_{args.size}_{args.placement}' + \
    ''.join(f'_{layer}-{n}x{l}' for layer, (n, l) in CASCADES.items()) + \
    (f'_rf-{args.rf}' if args.rf is not None else '') + (f'_sm-{args.sm_rf}' if args.sm_rf is not None else '')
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
        # ReLU after the first three layers; the last one feeds the softmax
        x = QActivation(quantized_relu(8, 2) if i < LAYERS - 1 else quantized_bits(8, 4), name=f'fc{i}_q')(x)
    out = Softmax(axis=-1, name='head_softmax')(x)
    return Model(inp, out, name=f'mlp_{args.size}')


model = build_model()
model.compile(optimizer=Adam(1e-3), loss='mse')
model.summary()
model.save('model.h5')

# ── HLS config ──
cfg = hls4ml.utils.config_from_keras_model(model, granularity='name')
for i in range(LAYERS):
    cfg['LayerName'][f'fc{i}']['Precision']['result'] = 'fixed<8,3,RND_CONV,SAT,0>'
    cfg['LayerName'][f'fc{i}_linear']['Precision']['result'] = 'fixed<8,3,RND_CONV,SAT,0>'
    if ALL_PL:
        cfg['LayerName'][f'fc{i}']['Precision']['accum'] = 'fixed<24,12>'   # 8 bit x 8 bit, summed up to 512 times

# the AIEs per layer, from the options
for layer, (num, length) in CASCADES.items():
    cfg['LayerName'][layer].update(cas_num=num, cas_length=length)

sm = cfg['LayerName']['head_softmax']
sm['Precision']['result'] = 'ufixed<8,0,RND_CONV,SAT,0>'
if not ALL_PL:
    sm.update({'approximation': 'hccs', 'cols_valid': OUT_WIDTH,
               'hccs': {'B': min(200, 32767 // OUT_WIDTH), 'S': 1, 'Dmax': 100}})
    if SOFTMAX_ON_PL:
        sm['run_on'] = 'pl'
        sm['pl_reuse_factor'] = SM_REUSE_FACTOR
else:
    cfg['Model']['Strategy'] = 'Resource'
    cfg['Model']['ReuseFactor'] = REUSE_FACTOR
    sm['ReuseFactor'] = SM_REUSE_FACTOR   # the Dense layers need a high reuse factor to fit; the softmax its own

aie_model = hls4ml.converters.convert_from_keras_model(
    model,
    hls_config=cfg,
    output_dir='proj',
    backend='aie',
    project_name='proj',
    batch_size=BATCH,
    iterations=ITERS,
    part=PLATFORM,
    target='pl' if ALL_PL else 'hardware',
    **({'pl_io_type': 'io_stream'} if ALL_PL else {}),
    pl_memory='uram',
    enable_pl_timing=True,
    pl_data_mover_mode='memory_stream',
)

# make all: AIE compile, HLS of the PL kernels, link, host program, SD card
aie_model.build()
