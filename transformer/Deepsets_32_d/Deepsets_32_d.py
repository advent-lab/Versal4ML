"""Deepsets_32_d (Deep Sets jet classifier) for the AIE4ML flow.

Paper architecture: input 32 x 21 (particles x features),
phi: [32, 32, 32, 32, 32], rho: [32, 10], then a softmax:

    z = mean_over_particles(phi(x))          # phi = ReLU Dense stack, shared per particle
    y = softmax(Dense(10)(rho(z)))           # rho = ReLU Dense stack

What runs where
---------------
* AIE : phi, the particle mean (transpose + Dense(1) + transpose), rho and the
        output softmax. The aggregation is a mean: a sum would need a weight of 1.0,
        which the [-1, 1) int8 kernel quantizer cannot hold (scale rho's first Dense
        by N to recover a sum-pooled checkpoint).

Physical padding (the AIE kernels have minimum tile widths)
-----------------------------------------------------------
* features: 21 padded to 24 (a multiple of 8). The host zero-fills the 3 extra lanes.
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
PROJECT_NAME = 'Deepsets_32_d'

# ── Paper hyper-parameters ──
N_PARTICLES = 32
N_FEATURES = 21
PHI = [32, 32, 32, 32, 32]
RHO = [32]          # hidden rho layers; the final Dense(NUM_CLASSES) is added in build_model
NUM_CLASSES = 10

# ── Physical (padded) shapes ──
def align(n, a):
    return -(-n // a) * a

FEAT_PAD = align(N_FEATURES, 8)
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
    inp = tf.keras.Input(batch_size=BATCH, shape=(N_PARTICLES, FEAT_PAD), name='inp')
    x = QActivation(AQ, name='inp_q')(inp)
    # phi: the same Dense stack applied to every particle
    for i, units in enumerate(PHI):
        x = qdense(x, units, f'phi{i}')
    # Permutation-invariant mean over particles: (N, P) -> (P, N) -> Dense(1, w=1/N) -> (1, P).
    # The backend has no pooling op and no standalone reshape, but a transpose view plus
    # a Dense over the particle axis is exact and maps onto the AIE matmul kernel.
    x = Permute((2, 1), name='pool_t')(x)
    x = QDense(1, name='pool_mean', kernel_quantizer=KQ, bias_quantizer=BQ,
               kernel_initializer=tf.keras.initializers.Constant(1.0 / N_PARTICLES),
               bias_initializer='zeros')(x)
    x = QActivation(AQ, name='pool_mean_act')(x)
    x = Permute((2, 1), name='pool_t2')(x)                           # (1, P)
    # rho
    for i, units in enumerate(RHO):
        x = qdense(x, units, f'rho{i}')
    x = qdense(x, OUT_LANES, 'logits', relu=False, out_q=SCQ)
    out = Softmax(axis=-1, name='out_softmax')(x)
    return Model(inp, out, name=PROJECT_NAME)


def init_inference_weights(model):
    """Pin the pooling weights to exactly 1/N (N a power of two, so exact in int8)."""
    pool = model.get_layer('pool_mean')
    pool.set_weights([np.full((N_PARTICLES, 1), 1.0 / N_PARTICLES, np.float32), np.zeros(1, np.float32)])


model = build_model()
init_inference_weights(model)
model.compile(optimizer=Adam(1e-3), loss='mse')
model.summary()
plot_model(model, to_file=PROJECT_NAME + '.png', show_shapes=True, show_layer_names=True, rankdir='TB')
model.save(PROJECT_NAME + '.h5')

# ---- Inference ----
jets = np.zeros((BATCH, N_PARTICLES, FEAT_PAD), np.float32)               # pad features stay zero
jets[..., :N_FEATURES] = np.random.uniform(-1, 1, size=(BATCH, N_PARTICLES, N_FEATURES))
probs = model.predict(jets)[:, 0, :NUM_CLASSES]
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
