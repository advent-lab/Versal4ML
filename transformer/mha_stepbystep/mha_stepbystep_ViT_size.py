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

MATRIX_DIM = 128
HIDDEN = 64                       # Dense applied to last dim: (BATCH,64,64) → (BATCH,64,64)
BATCH = 1                          # batch size — intentionally different from MATRIX_DIM
ITERS = 4
PLATFORM = 'xilinx_vek280_base_202520_1'

PROJECT_NAME = 'mha_dot_ViT_size'

def build_model():
    # 3D input: each sample is a (MATRIX_DIM, MATRIX_DIM) matrix
    inp = tf.keras.Input(batch_size=BATCH, shape=(MATRIX_DIM, MATRIX_DIM), name='inp')
    x = QActivation(quantized_bits(8, 0), name='input_quant')(inp)

    # Dense applies to last dim: (BATCH, 64, 64) → (BATCH, 64, 64)
    q = QDense(HIDDEN,
               kernel_quantizer=quantized_bits(8, 0, alpha=1),
               bias_quantizer=quantized_bits(8, 0, alpha=1),
               name='dense_q')(x)
    q = QActivation(quantized_bits(8, 0), name='quant_q')(q)

    k = QDense(HIDDEN,
               kernel_quantizer=quantized_bits(8, 0, alpha=1),
               bias_quantizer=quantized_bits(8, 0, alpha=1),
               name='dense_k')(x)
    k = QActivation(quantized_bits(8, 0), name='quant_k')(k)
    kT = layers.Permute((2, 1), name='transpose_k')(k)

    v = QDense(HIDDEN,
               kernel_quantizer=quantized_bits(8, 0, alpha=1),
               bias_quantizer=quantized_bits(8, 0, alpha=1),
               name='dense_v')(x)
    v = QActivation(quantized_bits(8, 0), name='quant_v')(v)

    # matmul: (BATCH, 64, 64) @ (BATCH, 64, 64) → (BATCH, 64, 64)
    # axes=[2, 1]: contract axis-2 of a (cols, size 64) with axis-1 of b (rows, size 64)
    score = layers.Dot(axes=[2, 1], name='dot_score')([q, kT])
    score = QActivation(quantized_bits(8, 0), name='quant_score')(score)
    # Softmax over the key dimension (axis=-1) to produce attention weights
    score = layers.Softmax(axis=-1, name='softmax_score')(score)
    score = QActivation(quantized_bits(8, 0), name='quant_attn')(score)

    final_out = layers.Dot(axes=[2, 1], name='dot_out')([score, v])
    final_out = QActivation(quantized_bits(8, 0), name='quant_final_out')(final_out)

    return Model(inp, final_out, name='matmul_qkv')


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

# ── ONNX export ──
# import tf2onnx
# spec = (tf.TensorSpec((BATCH, MATRIX_DIM, MATRIX_DIM), tf.float32, name='inp'),)
# onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=13)
# import onnx
# onnx.save(onnx_model, PROJECT_NAME + '.onnx')
# print('\nONNX model saved to ' + PROJECT_NAME + '.onnx')

# ── HLS config ──
cfg = hls4ml.utils.config_from_keras_model(model, granularity='name')

# Set layer precisions for key layers 
cfg['LayerName']['dot_score']['Precision']['result'] = 'fixed<8,3,RND_CONV,SAT,0>'
cfg['LayerName']['dot_out']['Precision']['result'] = 'fixed<8,3,RND_CONV,SAT,0>'
cfg['LayerName']['softmax_score']['Precision']['result'] = 'fixed<8,1,RND_CONV,SAT,0>'
cfg['LayerName']['dense_v']['Precision']['result'] = 'fixed<8,1,RND_CONV,SAT,0>'
cfg['LayerName']['dense_v_linear']['Precision']['result'] = 'fixed<8,3,TRN,WRAP,0>'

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
    trace_ir=True,  # dump logical IR after every pass
)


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