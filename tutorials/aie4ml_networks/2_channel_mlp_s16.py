"""Table III #2 — Channel MLP (MLP-Mixer S/16): 512 -> 2048 -> 512, batch 196.

Channel-mixing MLP operating on the channel dimension C=512 (input laid out as
[B*T, C]). Two QDense layers, ReLU on the hidden layer, linear output.
Modeled after dense_layers.py (QKeras, 8-bit, use_bias=False).
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.optimizers import Adam

from qkeras import QDense, QActivation, quantized_bits, quantized_relu

import hls4ml
from keras.utils import plot_model

np.random.seed(42)
tf.random.set_seed(42)

BATCH  = 196
N_IN   = 512
HIDDEN = 2048
ITERS  = 4
PLATFORM = 'xilinx_vek280_base_202520_1'

PROJECT_NAME = '2_channel_mlp_s16'


def build_model():
    inp = tf.keras.Input(batch_size=BATCH, shape=(N_IN,), name='inp')
    x = QActivation(quantized_bits(8, 0), name='input_quant')(inp)
    x = QDense(HIDDEN, kernel_quantizer=quantized_bits(8, 0, alpha=1), use_bias=False, name='dense_0')(x)
    x = QActivation(quantized_relu(8, 0), name='relu_0')(x)
    x = QDense(N_IN, kernel_quantizer=quantized_bits(8, 0, alpha=1), use_bias=False, name='dense_1')(x)
    out = QActivation(quantized_bits(8, 0), name='quant_out')(x)
    return Model(inp, out, name=PROJECT_NAME)


model = build_model()
model.compile(optimizer=Adam(1e-3), loss='mse')
model.summary()

plot_model(
    model,
    to_file=PROJECT_NAME + ".png",
    show_shapes=True,
    show_dtype=False,
    show_layer_names=True,
    rankdir="TB",   # vertical layout
)

model.save(PROJECT_NAME + ".h5")

# ── HLS config ──
cfg = hls4ml.utils.config_from_keras_model(model, granularity='name')

# Linear activation nodes are often omitted by hls4ml; pin their precision.
for name, layer_cfg in cfg.get('LayerName', {}).items():
    if name.endswith('_linear'):
        layer_cfg.setdefault('Precision', {})['result'] = 'fixed<8,3,TRN,WRAP,0>'

print('\nLayer precision summary:')
for name, layer_cfg in cfg.get('LayerName', {}).items():
    print(f"  {name}: {layer_cfg.get('Precision', {})}")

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
    trace_ir=False,
)

aie_model.write()
aie_model.compile()
aie_model.build()

# Simulation
x = np.random.random((BATCH, N_IN)).astype(np.float32)
y_aie = aie_model.predict(x, simulator='aie')[:BATCH]

from aie4ml.simulation import read_aie_report
report = read_aie_report(aie_model)

print('\n' + '=' * 60)
print('AIE SIMULATION REPORT')
print('=' * 60)

if 'throughput' in report:
    t = report['throughput']
    print('\n[Throughput]')
    print(f"  Avg : {t['Avg_GOPs']} GOPs")
    print(f"  Min : {t['Min_GOPs']} GOPs")
    print(f"  Max : {t['Max_GOPs']} GOPs")

if 'output_interval' in report:
    ii = report['output_interval']
    print('\n[Output Interval (ns)]')
    for name, vals in ii.items():
        if isinstance(vals, dict):
            print(f"  {name}:")
            for k, v in vals.items():
                print(f"    {k}: {v} ns")
