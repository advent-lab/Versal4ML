import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from qkeras import QDense, QActivation, quantized_bits, quantized_relu
import torch
import torch.nn as nn
from torch.optim import Adam

import hls4ml


np.random.seed(42)
tf.random.set_seed(42)

IN_FEATURES = 256
HIDDEN = 256

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.qfc1 = nn.Linear(IN_FEATURES, HIDDEN)
        self.qfc2 = nn.Linear(HIDDEN, HIDDEN)
        self.qfc3 = nn.Linear(HIDDEN, HIDDEN)
        self.qfc4 = nn.Linear(HIDDEN, HIDDEN)
        self.qfc5 = nn.Linear(HIDDEN, HIDDEN)
        self.qfc6 = nn.Linear(HIDDEN, HIDDEN)
        self.qfc7 = nn.Linear(HIDDEN, HIDDEN)
        self.qfc8 = nn.Linear(HIDDEN, HIDDEN)
        self.qfc9 = nn.Linear(HIDDEN, HIDDEN)
        self.qfc10 = nn.Linear(HIDDEN, HIDDEN)
        
    def forward(self, x):
        x = self.qfc1(x)
        x = self.qfc2(x)
        x = self.qfc3(x)
        x = self.qfc4(x)
        x = self.qfc5(x)
        x = self.qfc6(x)
        x = self.qfc7(x)
        x = self.qfc8(x)
        x = self.qfc9(x)
        x = self.qfc10(x)

        return x

model = MyModel()
model.eval()
# model = build_qkeras_model()
# model = build_pytorch_model()
# Create optimizer and loss function
# optimizer = Adam(model.parameters(), lr=1e-3)
# loss_fn = nn.MSELoss()

# Test forward pass
# batch_size = 256
# x = torch.randn(batch_size, IN_FEATURES, dtype=torch.float32)
# y = model(x)
# model.compile(optimizer=Adam(1e-3), loss="mse")

# model.summary()
print(model)

# Create HLS config from model
# cfg = hls4ml.utils.config_from_keras_model(model, granularity='name')
cfg = hls4ml.utils.config_from_pytorch_model(model, default_precision='fixed<8,3,TRN,WRAP,0>',input_shape=(IN_FEATURES,), granularity='name')
# Explicitly set output precision for last layer when activation is linear.
# Needed because hls4ml may omit linear activation nodes in the graph.
for i in range(1, 11):
    cfg['LayerName'][f'qfc{i}']['Precision'] = 'fixed<8,3,TRN,WRAP,0>'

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
BATCH = 64
ITERS = 10
PLATFORM = 'xilinx_vek280_base_202520_1'

# aie_model = hls4ml.converters.convert_from_keras_model(
#     model,
#     hls_config=cfg,
#     output_dir='proj_aie',
#     backend='aie',
#     project_name='proj_aie',
#     batch_size=BATCH,
#     iterations=ITERS,
#     part = PLATFORM
# )

aie_model = hls4ml.converters.convert_from_pytorch_model(
    model,
    hls_config=cfg,
    output_dir='aie_int8_L10',
    backend='aie',
    project_name='proj_aie',
    batch_size=BATCH,
    iterations=ITERS,
    part = PLATFORM
)

# hls_model.compile()
# aie_model.write()
aie_model.compile()

# print("Models compiled.")
# # excute aie_model prediction to generate x86 simulator output
x = np.random.random((BATCH, IN_FEATURES)).astype(np.float32)
y_aie = aie_model.predict(x, simulator='x86')[:BATCH]


# print("Building AIE project...")
aie_model.build()

print("AIE build & compile completed.")
y_aie = aie_model.predict(x, simulator='aie')[:BATCH]
from aie4ml.simulation import read_aie_report
report = read_aie_report(aie_model)
report