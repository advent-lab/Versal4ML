"""Paper Table 2: the 263K MLP (4 Dense layers 256 -> 256 and a softmax, int8, batch 256) with each layer on the AIE (A)
or the PL (P).

    python partition_mlp_250k.py <placement> [reuse_factor]

placement      5 letters for fc0 fc1 fc2 fc3 softmax, e.g. AAAPP. fc0 stays on the AIE. PPPPP = one PL kernel.
reuse_factor   of the Dense layers on the PL (default 16; a softmax on the PL uses 1).
               PPPPP: of the whole kernel (default 64; its softmax uses 2).
"""
import os
import sys

import hls4ml
import tensorflow as tf
from qkeras import QActivation, QDense, quantized_bits, quantized_relu
from tensorflow.keras import Model
from tensorflow.keras.layers import Softmax
from tensorflow.keras.optimizers import Adam

# Seeds Python's random, numpy and TensorFlow together, so every run gets the same weights.
tf.keras.utils.set_random_seed(42)

PLACEMENT = sys.argv[1]
ALL_PL = PLACEMENT == 'PPPPP'
REUSE_FACTOR = int(sys.argv[2]) if len(sys.argv) > 2 else (64 if ALL_PL else 16)
assert len(PLACEMENT) == 5 and set(PLACEMENT) <= {'A', 'P'}, 'placement: 5 letters A or P, e.g. AAAPP'
assert ALL_PL or PLACEMENT[0] == 'A', 'fc0 stays on the AIE (only PPPPP puts it on the PL)'

N_IN = 256           # width of every layer
N_DENSE = 4          # Dense layers
BATCH = 256          # rows per inference
ITERS = 4
PLATFORM = 'xilinx_vek280_base_202520_1'

PROJECT_NAME = f'mlp_250k_{PLACEMENT}' + (f'_rf{sys.argv[2]}' if len(sys.argv) > 2 else '')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), PROJECT_NAME)
os.makedirs(OUT, exist_ok=True)
os.chdir(OUT)   # everything below is written into OUT, with relative paths as in the tutorials


def build_model():
    inp = tf.keras.Input(batch_size=BATCH, shape=(N_IN,), name='inp')
    x = QActivation(quantized_bits(8, 2), name='inp_q')(inp)
    for i in range(N_DENSE):
        x = QDense(N_IN, kernel_quantizer=quantized_bits(8, 0, alpha=1), bias_quantizer=quantized_bits(8, 2, alpha=1),
                   name=f'fc{i}')(x)
        # ReLU after the first three layers; the last one feeds the softmax
        x = QActivation(quantized_relu(8, 2) if i < N_DENSE - 1 else quantized_bits(8, 4), name=f'fc{i}_q')(x)
    out = Softmax(axis=-1, name='head_softmax')(x)
    return Model(inp, out, name='mlp_250k')


model = build_model()
model.compile(optimizer=Adam(1e-3), loss='mse')
model.summary()
model.save('model.h5')

# ── HLS config ──
cfg = hls4ml.utils.config_from_keras_model(model, granularity='name')

for i in range(N_DENSE):
    cfg['LayerName'][f'fc{i}']['Precision']['result'] = 'fixed<8,3,RND_CONV,SAT,0>'
    cfg['LayerName'][f'fc{i}_linear']['Precision']['result'] = 'fixed<8,3,RND_CONV,SAT,0>'
    if ALL_PL:
        cfg['LayerName'][f'fc{i}']['Precision']['accum'] = 'fixed<24,12>'   # 8 bit x 8 bit, summed 256 times
    elif PLACEMENT[i] == 'P':
        cfg['LayerName'][f'fc{i}']['run_on'] = 'pl'
        cfg['LayerName'][f'fc{i}']['pl_reuse_factor'] = REUSE_FACTOR

sm = cfg['LayerName']['head_softmax']
sm['Precision']['result'] = 'ufixed<8,0,RND_CONV,SAT,0>'
if ALL_PL:
    cfg['Model']['Strategy'] = 'Resource'
    cfg['Model']['ReuseFactor'] = REUSE_FACTOR
    sm['ReuseFactor'] = 2
else:
    # B = 127 = 32767 // 256, so the sum over 256 columns fits in int16
    sm['approximation'] = 'hccs'
    sm['cols_valid'] = N_IN
    sm['hccs'] = {'B': 127, 'S': 1, 'Dmax': 100}
    if PLACEMENT[4] == 'P':
        sm['run_on'] = 'pl'
        sm['pl_reuse_factor'] = 1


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
