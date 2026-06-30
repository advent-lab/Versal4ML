# Table III — MLP-Mixer / standalone MLP networks (Keras / QKeras)

Keras model definitions for the five networks in **Table III** ("Performance of
MLP-Mixer and standalone MLP blocks using AIE4ML, fully on-chip execution").
Modeled after `dense_layers.py` (QKeras `QDense` + `QActivation`, 8-bit
quantization, `use_bias=False`).

## How the table maps to layers

For a Dense layer with batch `B`, in-features `I`, out-features `O` the op count
is `2·B·I·O` (one multiply + one add per MAC). This reproduces the **MOPs**
column exactly, which fixes the architecture of each row:

| # | Operation        | Batch (`B`) | In  | Layer dims        | MOPs (calc)            | MOPs (paper) |
|---|------------------|-------------|-----|-------------------|------------------------|--------------|
| 1 | Token MLP — S/16 | 512         | 196 | 196 → 256 → 196   | 2·512·(196·256·2)≈102M | 102          |
| 2 | Channel MLP S/16 | 196         | 512 | 512 → 2048 → 512  | 2·196·(512·2048·2)≈822M| 822          |
| 3 | Token MLP — L/16 | 1024        | 196 | 196 → 512 → 196   | 2·1024·(196·512·2)≈411M| 411          |
| 4 | 2-Layer MLP      | 256         | 1024| 1024 → 1024 → 1024| 2·256·(1024²·2)≈1074M  | 1074         |
| 5 | 7-Layer MLP      | 1           | 512 | 512 → … → 512 (×7)| 2·1·7·512²≈3.7M        | 3.7          |

**Notes / design choices**
- *Activation:* MLP-Mixer uses GELU, but the AIE4ML backend supports only
  linear + **ReLU**. ReLU is placed after every hidden Dense; the final Dense of
  each block stays linear (typical MLP output). MOPs/throughput are
  activation-independent, so this does not change the benchmark.
- *Bias:* `use_bias=False`, matching `dense_layers.py`. (AIE4ML supports
  optional bias if you want it later.)
- *Quantization:* 8-bit weights/activations (`quantized_bits(8,0)` /
  `quantized_relu(8,0)`), `alpha=1`.
- The "Token MLP" rows operate on the **token** dimension `T=196` (the MLP-Mixer
  token-mixing block, input transposed to `[B·C, T]`); the "Channel MLP" row
  operates on the **channel** dimension `C=512` (`[B·T, C]`).

---

## Shared boilerplate

```python
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.optimizers import Adam

from qkeras import QDense, QActivation, quantized_bits, quantized_relu

import hls4ml

np.random.seed(42)
tf.random.set_seed(42)

PLATFORM = 'xilinx_vek280_base_202520_1'
ITERS    = 4


def convert_and_build(model, project_name, batch):
    """Same flow as dense_layers.py: hls4ml config -> AIE backend -> build."""
    cfg = hls4ml.utils.config_from_keras_model(model, granularity='name')

    # Linear activation nodes are often omitted by hls4ml; pin their precision.
    for name, layer_cfg in cfg.get('LayerName', {}).items():
        if name.endswith('_linear'):
            layer_cfg.setdefault('Precision', {})['result'] = 'fixed<8,3,TRN,WRAP,0>'

    aie_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=cfg,
        output_dir='proj_aie_' + project_name,
        backend='aie',
        project_name='proj_aie_' + project_name,
        batch_size=batch,
        iterations=ITERS,
        part=PLATFORM,
        trace_ir=False,
    )
    aie_model.write()
    aie_model.compile()
    aie_model.build()
    return aie_model
```

---

## 1. Token MLP — S/16   (`196 → 256 → 196`, batch 512)

```python
BATCH, N_IN, HIDDEN = 512, 196, 256

def build_token_mlp_s16():
    inp = tf.keras.Input(batch_size=BATCH, shape=(N_IN,), name='inp')
    x = QActivation(quantized_bits(8, 0), name='input_quant')(inp)
    x = QDense(HIDDEN, kernel_quantizer=quantized_bits(8, 0, alpha=1),
               use_bias=False, name='dense_0')(x)
    x = QActivation(quantized_relu(8, 0), name='relu_0')(x)
    x = QDense(N_IN, kernel_quantizer=quantized_bits(8, 0, alpha=1),
               use_bias=False, name='dense_1')(x)
    out = QActivation(quantized_bits(8, 0), name='quant_out')(x)
    return Model(inp, out, name='token_mlp_s16')
```

## 2. Channel MLP — S/16   (`512 → 2048 → 512`, batch 196)

```python
BATCH, N_IN, HIDDEN = 196, 512, 2048

def build_channel_mlp_s16():
    inp = tf.keras.Input(batch_size=BATCH, shape=(N_IN,), name='inp')
    x = QActivation(quantized_bits(8, 0), name='input_quant')(inp)
    x = QDense(HIDDEN, kernel_quantizer=quantized_bits(8, 0, alpha=1),
               use_bias=False, name='dense_0')(x)
    x = QActivation(quantized_relu(8, 0), name='relu_0')(x)
    x = QDense(N_IN, kernel_quantizer=quantized_bits(8, 0, alpha=1),
               use_bias=False, name='dense_1')(x)
    out = QActivation(quantized_bits(8, 0), name='quant_out')(x)
    return Model(inp, out, name='channel_mlp_s16')
```

## 3. Token MLP — L/16   (`196 → 512 → 196`, batch 1024)

```python
BATCH, N_IN, HIDDEN = 1024, 196, 512

def build_token_mlp_l16():
    inp = tf.keras.Input(batch_size=BATCH, shape=(N_IN,), name='inp')
    x = QActivation(quantized_bits(8, 0), name='input_quant')(inp)
    x = QDense(HIDDEN, kernel_quantizer=quantized_bits(8, 0, alpha=1),
               use_bias=False, name='dense_0')(x)
    x = QActivation(quantized_relu(8, 0), name='relu_0')(x)
    x = QDense(N_IN, kernel_quantizer=quantized_bits(8, 0, alpha=1),
               use_bias=False, name='dense_1')(x)
    out = QActivation(quantized_bits(8, 0), name='quant_out')(x)
    return Model(inp, out, name='token_mlp_l16')
```

## 4. 2-Layer MLP   (`1024 → 1024 → 1024`, batch 256)

```python
BATCH, N_IN, HIDDEN = 256, 1024, 1024

def build_2layer_mlp():
    inp = tf.keras.Input(batch_size=BATCH, shape=(N_IN,), name='inp')
    x = QActivation(quantized_bits(8, 0), name='input_quant')(inp)
    x = QDense(HIDDEN, kernel_quantizer=quantized_bits(8, 0, alpha=1),
               use_bias=False, name='dense_0')(x)
    x = QActivation(quantized_relu(8, 0), name='relu_0')(x)
    x = QDense(HIDDEN, kernel_quantizer=quantized_bits(8, 0, alpha=1),
               use_bias=False, name='dense_1')(x)
    out = QActivation(quantized_bits(8, 0), name='quant_out')(x)
    return Model(inp, out, name='mlp_2layer')
```

## 5. 7-Layer MLP   (`512 → 512` ×7, batch 1)

```python
BATCH, N_IN, HIDDEN, N_LAYERS = 1, 512, 512, 7

def build_7layer_mlp():
    inp = tf.keras.Input(batch_size=BATCH, shape=(N_IN,), name='inp')
    x = QActivation(quantized_bits(8, 0), name='input_quant')(inp)
    for h in range(N_LAYERS):
        x = QDense(HIDDEN, kernel_quantizer=quantized_bits(8, 0, alpha=1),
                   use_bias=False, name=f'dense_{h}')(x)
        # ReLU on every hidden layer; final layer kept linear.
        if h < N_LAYERS - 1:
            x = QActivation(quantized_relu(8, 0), name=f'relu_{h}')(x)
    out = QActivation(quantized_bits(8, 0), name='quant_out')(x)
    return Model(inp, out, name='mlp_7layer')
```

---

## Driver (build any/all of them)

```python
if __name__ == '__main__':
    builders = {
        'token_mlp_s16':   (build_token_mlp_s16,   512),
        'channel_mlp_s16': (build_channel_mlp_s16, 196),
        'token_mlp_l16':   (build_token_mlp_l16,   1024),
        'mlp_2layer':      (build_2layer_mlp,      256),
        'mlp_7layer':      (build_7layer_mlp,      1),
    }
    for name, (fn, batch) in builders.items():
        model = fn()
        model.compile(optimizer=Adam(1e-3), loss='mse')
        model.summary()
        # convert_and_build(model, name, batch)   # uncomment to run AIE flow
```
