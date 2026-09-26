"""JSC_XL_d (MLP jet-substructure classifier) for the AIE4ML flow.

Paper architecture: input 64 x 16 (particles x features), nodes per layer
[128, 128, 64, 64, 64, 64, 64, 5], then a softmax:

    y = softmax(Dense(5)(ReLU(Dense(..)(... ReLU(Dense(128)(flatten(x)))))))

What runs where
---------------
* Host : flatten the jet (a pure memory-layout change).
* AIE  : every Dense (ReLU fused) and the output softmax.

Physical padding (the AIE kernels have minimum tile widths)
-----------------------------------------------------------
* input   : 64 x 16 = 1024 features, already tile-aligned (no padding).
* classes : NUM_CLASSES padded to 64 lanes for the output softmax; `cols_valid`
            masks the pad lanes out of the max and the sum, so the result is exact.
            64 (not 32) because the output is a single row and a PL stream word is
            64 B: a 32 B row would need sub-word padding the data mover lacks.
When loading a trained checkpoint, zero-fill every padded weight row/column. The
random weights below do not enforce that.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Softmax, Permute
from tensorflow.keras.optimizers import Adam

from qkeras import QDense, QActivation, quantized_bits, quantized_relu

import hls4ml
from keras.utils import plot_model

np.random.seed(42)
tf.random.set_seed(42)

PLATFORM = 'xilinx_vek280_base_202520_1'
PROJECT_NAME = 'JSC_XL_d'

# ── Paper hyper-parameters ──
N_PARTICLES = 64
N_FEATURES = 16
HIDDEN = [128, 128, 64, 64, 64, 64, 64]       # ReLU hidden layers
NUM_CLASSES = 5

# ── Physical (padded) shapes ──
def align(n, a):
    return -(-n // a) * a


OUT_LANES = align(NUM_CLASSES, 64)   # one output row must fill a 64 B stream word
BATCH = 1
ITERS = 4
COLUMN_START = 1
SHARED_BUFFER_NUM_BUFFERS = 1

# ---- Quantizers ----
KQ = quantized_bits(8, 0, alpha=1)   # kernels, [-1, 1)
BQ = quantized_bits(8, 2, alpha=1)   # biases, [-4, 4)
AQ = quantized_bits(8, 2)            # activations, [-4, 4)
SCQ = quantized_bits(8, 4)           # logits, [-16, 16)


def qdense(x, units, name, relu=True, out_q=AQ):
    """QDense + output quantizer (ReLU fuses into the Dense on the AIE)."""
    x = QDense(units, name=name, kernel_quantizer=KQ, bias_quantizer=BQ)(x)
    return QActivation(quantized_relu(8, 0) if relu else out_q, name=f'{name}_act')(x)


def build_model():
    # The host flattens the (N_PARTICLES, N_FEATURES) jet row-major into one vector;
    # that is a pure memory-layout change, so the model input is already flat.
    inp = tf.keras.Input(batch_size=BATCH, shape=(N_PARTICLES * N_FEATURES,), name='inp')
    x = QActivation(AQ, name='inp_q')(inp)
    for i, units in enumerate(HIDDEN):
        x = qdense(x, units, f'fc{i}')
    x = qdense(x, OUT_LANES, 'logits', relu=False, out_q=SCQ)
    out = Softmax(axis=-1, name='out_softmax')(x)
    return Model(inp, out, name=PROJECT_NAME)


def init_inference_weights(model):
    pass


model = build_model()
init_inference_weights(model)
model.compile(optimizer=Adam(1e-3), loss='mse')
model.summary()
plot_model(model, to_file=PROJECT_NAME + '.png', show_shapes=True, show_layer_names=True, rankdir='TB')
model.save(PROJECT_NAME + '.h5')

# ---- Inference ----
jets = np.random.uniform(-1, 1, size=(BATCH, N_PARTICLES, N_FEATURES)).astype(np.float32)
probs = model.predict(jets.reshape(BATCH, -1))[:, :NUM_CLASSES]
print('softmax:', probs[0], ' predicted class:', int(np.argmax(probs[0])))

# ── HLS config ──
cfg = hls4ml.utils.config_from_keras_model(model, granularity='name')
UINT8_PROB = 'ufixed<8,0,RND_CONV,SAT,0>'

# HCCS integer-softmax knobs; needs cols*B <= 32767. Calibrate on real data.
out_sm = cfg['LayerName']['out_softmax']
out_sm.update({'approximation': 'hccs', 'hccs': {'B': min(200, 32767 // OUT_LANES), 'S': 1, 'Dmax': 100}})
out_sm['cols_valid'] = NUM_CLASSES
out_sm.setdefault('Precision', {})['result'] = UINT8_PROB

print('\nLayer precision summary:')
for nm, lc in cfg['LayerName'].items():
    print(f"  {nm}: {lc.get('Precision', {})}")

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
    column_start=COLUMN_START,
    shared_buffer_num_buffers=SHARED_BUFFER_NUM_BUFFERS,
    trace_ir=True,
    target='hardware',                     # hardware | aie
    pl_memory='uram',                      # uram | bram
    enable_pl_timing=True,
    pl_data_mover_mode='memory_stream',    # benchmark | memory_stream | external_stream
)

aie_model.compile()   # x86 simulation
aie_model.build()     # AIE build
