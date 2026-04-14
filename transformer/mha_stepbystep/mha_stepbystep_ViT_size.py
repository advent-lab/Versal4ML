"""Two-branch model: dense_a and dense_b each project to (MATRIX_DIM × MATRIX_DIM),
reshaped to square matrices, then multiplied via batched matmul:
  (BATCH, MATRIX_DIM, MATRIX_DIM) @ (BATCH, MATRIX_DIM, MATRIX_DIM) → (BATCH, MATRIX_DIM, MATRIX_DIM)
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import Adam

from qkeras import QDense, QActivation, quantized_bits

import hls4ml
from keras.utils import plot_model

np.random.seed(42)
tf.random.set_seed(42)

MATRIX_DIM = 196
HIDDEN = 192                       # Dense applied to last dim: (BATCH,64,64) → (BATCH,64,64)
BATCH = 1                          # batch size — intentionally different from MATRIX_DIM
ITERS = 4
PLATFORM = 'xilinx_vek280_base_202520_1'

PROJECT_NAME = 'mha_dot_ViT_size'

def build_model():
    # 3D input: each sample is a (MATRIX_DIM, MATRIX_DIM) matrix
    inp = tf.keras.Input(batch_size=BATCH, shape=(MATRIX_DIM, MATRIX_DIM), name='inp')
    x = QActivation(quantized_bits(8, 0), name='input_quant')(inp)

    # Dense applies to last dim: (BATCH, 64, 64) → (BATCH, 64, 64)
    a = QDense(HIDDEN,
               kernel_quantizer=quantized_bits(8, 0, alpha=1),
               bias_quantizer=quantized_bits(8, 0, alpha=1),
               name='dense_a')(x)
    a = QActivation(quantized_bits(8, 0), name='quant_a')(a)

    b = QDense(HIDDEN,
               kernel_quantizer=quantized_bits(8, 0, alpha=1),
               bias_quantizer=quantized_bits(8, 0, alpha=1),
               name='dense_b')(x)
    b = QActivation(quantized_bits(8, 0), name='quant_b')(b)
    # Transpose K: (BATCH, seq, head_dim) → (BATCH, head_dim, seq)
    # so dot_ab contracts a's axis-2 (head_dim=192) with b_T's axis-1 (head_dim=192)
    # giving attention scores of shape (BATCH, seq, seq) = (BATCH, 196, 196)
    b = layers.Permute((2, 1), name='transpose_b')(b)

    c = QDense(HIDDEN,
               kernel_quantizer=quantized_bits(8, 0, alpha=1),
               bias_quantizer=quantized_bits(8, 0, alpha=1),
               name='dense_c')(x)
    c = QActivation(quantized_bits(8, 0), name='quant_c')(c)

    # matmul: (BATCH, 64, 64) @ (BATCH, 64, 64) → (BATCH, 64, 64)
    # axes=[2, 1]: contract axis-2 of a (cols, size 64) with axis-1 of b (rows, size 64)
    out = layers.Dot(axes=[2, 1], name='dot_ab')([a, b])
    out = QActivation(quantized_bits(8, 0), name='quant_out')(out)
   
    final_out = layers.Dot(axes=[2, 1], name='dot_c')([out, c])
    final_out = QActivation(quantized_bits(8, 0), name='quant_final')(final_out)

    return Model(inp, final_out, name='matmul_64x64')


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

# ── ONNX export ──
import tf2onnx
spec = (tf.TensorSpec((BATCH, MATRIX_DIM, MATRIX_DIM), tf.float32, name='inp'),)
onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=13)
import onnx
onnx.save(onnx_model, PROJECT_NAME + '.onnx')
print('\nONNX model saved to ' + PROJECT_NAME + '.onnx')

# ── HLS config ──
cfg = hls4ml.utils.config_from_keras_model(model, granularity='name')

# dot_out accumulator defaults to 'auto' — pin to int8
cfg['LayerName']['dot_ab']['Precision']['result'] = 'fixed<8,3,RND_CONV,SAT,0>'
cfg['LayerName']['dot_c']['Precision']['result'] = 'fixed<8,3,RND_CONV,SAT,0>'
# dense_c_linear and quant_c share the same hls4ml output var as dense_c ('layer18_out'),
# so FuseActivationCasts bypasses are self-referential no-ops and never update the tensor
# precision.  Pin dense_c result directly to the final int8 precision that dot_c consumes.
cfg['LayerName']['dense_c']['Precision']['result'] = 'fixed<8,1,RND_CONV,SAT,0>'
cfg['LayerName']['dense_c_linear']['Precision']['result'] = 'fixed<8,3,TRN,WRAP,0>'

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
)

aie_model.dump()

aie_model.write()
aie_model.compile()
aie_model.build()

# Simulation
x = np.random.random((BATCH, MATRIX_DIM, MATRIX_DIM)).astype(np.float32)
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