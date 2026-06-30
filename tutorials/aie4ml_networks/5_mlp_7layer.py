"""Table III #5 — 7-Layer MLP: 512 -> 512 (x7), batch 1.

Standalone deep MLP, seven QDense layers of 512 units. ReLU on every hidden
layer; the final Dense stays linear. Modeled after dense_layers.py (QKeras,
8-bit, use_bias=False).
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

BATCH    = 1
N_IN     = 512
HIDDEN   = 512
N_LAYERS = 7
ITERS    = 4
PLATFORM = 'xilinx_vek280_base_202520_1'

PROJECT_NAME = 'mlp_7layer_temp'


def build_model():
    inp = tf.keras.Input(batch_size=BATCH, shape=(N_IN,), name='inp')
    x = QActivation(quantized_bits(8, 0), name='input_quant')(inp)
    for h in range(N_LAYERS):
        x = QDense(HIDDEN, kernel_quantizer=quantized_bits(8, 0, alpha=1), use_bias=False, name=f'dense_{h}')(x)
        # ReLU on every hidden layer; final layer kept linear.
        if h < N_LAYERS - 1:
            x = QActivation(quantized_relu(8, 0), name=f'relu_{h}')(x)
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
    trace_ir=True,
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
