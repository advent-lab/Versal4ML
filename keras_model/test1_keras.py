import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

from qkeras import QDense, QActivation, quantized_bits, quantized_relu

import hls4ml


np.random.seed(42)
tf.random.set_seed(42)

IN_FEATURES = 128
HIDDEN = 256
OUT_FEATURES = 64


def build_qkeras_model(in_features=128, hidden=256, out_features=64):
    model = Sequential([
        QActivation(quantized_bits(8, 2), name="input_quant", input_shape=(in_features,)),
        QDense(hidden,
               name="qfc1",
               kernel_quantizer=quantized_bits(8,0,alpha=1),
               bias_quantizer=quantized_bits(8,2,alpha=1)),
        QActivation(quantized_relu(8,0), name="qrelu1"),
        QDense(out_features,
               name="qfc2",
               kernel_quantizer=quantized_bits(8,0,alpha=1),
               bias_quantizer=quantized_bits(8,2,alpha=1)),
        QActivation(quantized_bits(8,2), name="output_quant"),
    ])
    return model
    

model = build_qkeras_model()

model.compile(optimizer=Adam(1e-3), loss="mse")

model.summary()

# Create HLS config from model
cfg = hls4ml.utils.config_from_keras_model(model, granularity='name')

# Explicitly set output precision for last layer when activation is linear.
# Needed because hls4ml may omit linear activation nodes in the graph.
cfg['LayerName']['qfc2']['Precision'] = 'fixed<8,3,TRN,WRAP,0>'
cfg['LayerName']['qfc2_linear']['Precision'] = 'fixed<8,3,TRN,WRAP,0>'

print('Layer precision summary:')
for name, layer_cfg in cfg.get('LayerName', {}).items():
    print(f"  {name}: {layer_cfg.get('Precision', {})}")

# hls_model = hls4ml.converters.convert_from_keras_model(
#     model,
#     hls_config=cfg,
#     output_dir='proj_hls',
#     project_name='proj_hls',
#     bit_exact=True,
# )

# You can specify the batch size and number of graph iterations for AIE backend
BATCH = 8
ITERS = 10
PLATFORM = 'xilinx_vek280_base_202520_1'

aie_model = hls4ml.converters.convert_from_keras_model(
    model,
    hls_config=cfg,
    output_dir='proj_aie',
    backend='aie',
    project_name='proj_aie',
    batch_size=BATCH,
    iterations=ITERS,
    part = PLATFORM
)

# hls_model.compile()
aie_model.write()
aie_model.compile()
aie_model.build()

# print("Models compiled.")
# # excute aie_model prediction to generate x86 simulator output
x = np.random.random((BATCH, IN_FEATURES)).astype(np.float32)
y_aie = aie_model.predict(x, simulator='aie')[:BATCH]


# print("Building AIE project...")


# print("AIE build & compile completed.")
# from aie4ml.simulation import read_aie_report
# report = read_aie_report(aie_model)
# report