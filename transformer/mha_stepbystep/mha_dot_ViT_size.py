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

SEQ_LEN = 128
EMBED_DIM = 128
NUM_HEADS = 2
HEAD_DIM = 64                      # NUM_HEADS * HEAD_DIM == EMBED_DIM
BATCH = 1
ITERS = 4
PLATFORM = 'xilinx_vek280_base_202520_1'

PROJECT_NAME = 'ViT_mha_2head'

SCALE = 1.0 / np.sqrt(HEAD_DIM)


def _head_projection(x, name):
    d = QDense(HEAD_DIM,
               kernel_quantizer=quantized_bits(8, 0, alpha=1),
               bias_quantizer=quantized_bits(8, 0, alpha=1),
               name=name)(x)
    return QActivation(quantized_bits(8, 0), name=f'quant_{name}')(d)


def _attention_head(x, head_idx):
    h = head_idx
    q = _head_projection(x, f'dense_q_{h}')
    k = _head_projection(x, f'dense_k_{h}')
    v = _head_projection(x, f'dense_v_{h}')

    kT = layers.Permute((2, 1), name=f'transpose_k_{h}')(k)

    score = layers.Dot(axes=[2, 1], name=f'dot_score_{h}')([q, kT])
    # score = layers.Lambda(lambda t: t * SCALE, name=f'scale_score_{h}')(score)
    score = QActivation(quantized_bits(8, 0), name=f'quant_score_{h}')(score)

    score = layers.Softmax(axis=-1, name=f'softmax_score_{h}')(score)
    score = QActivation(quantized_bits(8, 0), name=f'quant_attn_{h}')(score)

    head_out = layers.Dot(axes=[2, 1], name=f'dot_out_{h}')([score, v])
    head_out = QActivation(quantized_bits(8, 0), name=f'quant_head_{h}')(head_out)
    return head_out


def build_model():
    # (BATCH, SEQ_LEN, EMBED_DIM) — sequence of tokens
    inp = tf.keras.Input(batch_size=BATCH, shape=(SEQ_LEN, EMBED_DIM), name='inp')
    x = QActivation(quantized_bits(8, 0), name='input_quant')(inp)

    heads = [_attention_head(x, h) for h in range(NUM_HEADS)]
    concat = layers.Concatenate(axis=-1, name='concat_heads')(heads)

    out = QDense(EMBED_DIM,
                 kernel_quantizer=quantized_bits(8, 0, alpha=1),
                 bias_quantizer=quantized_bits(8, 0, alpha=1),
                 name='dense_out')(concat)
    out = QActivation(quantized_bits(8, 0), name='quant_final_out')(out)

    return Model(inp, out, name='mha_2head')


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

# Set layer precisions for per-head attention layers
for h in range(NUM_HEADS):
    cfg['LayerName'][f'dot_score_{h}']['Precision']['result']     = 'fixed<8,3,RND_CONV,SAT,0>'
    cfg['LayerName'][f'dot_out_{h}']['Precision']['result']       = 'fixed<8,3,RND_CONV,SAT,0>'
    cfg['LayerName'][f'softmax_score_{h}']['Precision']['result'] = 'fixed<8,1,RND_CONV,SAT,0>'
    cfg['LayerName'][f'dense_v_{h}']['Precision']['result']       = 'fixed<8,1,RND_CONV,SAT,0>'
    cfg['LayerName'][f'dense_v_{h}_linear']['Precision']['result'] = 'fixed<8,3,TRN,WRAP,0>'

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
x = np.random.random((BATCH, SEQ_LEN, EMBED_DIM)).astype(np.float32)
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