# %%
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Layer, Add, Softmax, LayerNormalization, Reshape, Permute,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.initializers import RandomNormal

from qkeras import QDense, QActivation, quantized_bits, quantized_relu

import hls4ml
from keras.utils import plot_model

# %%
np.random.seed(42)
tf.random.set_seed(42)

# %%

PLATFORM = 'xilinx_vek280_base_202520_1'

PROJECT_NAME = 'ViT_Transformer_qkeras'

# Quantized ViT-Tiny (QKeras)
# **Vision Transformer (ViT-Tiny)** using the QKeras functional API.
# Weighted layers (patch projection, Q/K/V, MLP, classifier) are quantized `QConv2D`/`QDense`.
# The transformer math maps onto the AIE4ML op library:
#   * **MatMul**      → `QMatMul` (Q·Kᵀ and attn·V, the two purple MatMul blocks)
#   * **Softmax**     → `keras.layers.Softmax` (green SoftMax block)
#   * **LayerNorm**   → `keras.layers.LayerNormalization` (yellow Norm blocks)
#   * **Elementwise** → `keras.layers.Add` (the residual `+` in the encoder)
# ViT-Tiny reference config: embed_dim=192, heads=3, head_dim=64, depth=12, mlp=768,
# seq_len=197 (224×224 image, 16×16 patches → 196 tokens + 1 class token).
# Depth-12 at seq_len 197 is very large to *simulate* on AIE, so the defaults below
# use a reduced seq_len/depth. Bump them back to the reference values for the full model.

# %%
# ---- Shared quantizers (keep consistent with the rest of the tutorial) ----
KQ = quantized_bits(8, 0, alpha=1)   # kernels, [-1, 1)
BQ = quantized_bits(8, 2, alpha=1)   # biases, [-4, 4)
AQ = quantized_bits(8, 2)            # generic activations (signed), [-4, 4)
SQ = quantized_relu(8, 0)            # softmax outputs: unsigned [0, 1), full 8-bit resolution
SCQ = quantized_bits(8, 4)           # attention scores / logits, [-16, 16) — calibrate on real data

# %%
class QMatMul(Layer):
    """Batched matmul of two token tensors, with an optional 1/sqrt(d) scale.

    Maps to the AIE4ML matmul op. Inputs are a list [a, b] shaped
    (batch, heads, N, d). `transpose_b` gives the Q·Kᵀ score matrix.
    """

    def __init__(self, transpose_b=False, scale=1.0, **kwargs):
        super().__init__(**kwargs)
        self.transpose_b = transpose_b
        self.scale = float(scale)

    def call(self, inputs):
        a, b = inputs
        out = tf.matmul(a, b, transpose_b=self.transpose_b)
        if self.scale != 1.0:
            out = out * self.scale
        return out

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"transpose_b": self.transpose_b, "scale": self.scale})
        return cfg

# %%
def mlp_block(x, dim, hidden, prefix):
    """Encoder MLP: Dense → GELU-ish ReLU → Dense (the blue MLP block)."""
    x = QDense(hidden, name=f"{prefix}_fc1",
               kernel_quantizer=KQ, bias_quantizer=BQ)(x)
    x = QActivation(quantized_relu(8, 0), name=f"{prefix}_act")(x)
    x = QDense(dim, name=f"{prefix}_fc2",
               kernel_quantizer=KQ, bias_quantizer=BQ)(x)
    return QActivation(AQ, name=f"{prefix}_out")(x)

# %%
def multi_head_attention(x, dim, heads, prefix):
    """Scaled dot-product multi-head attention (both attention diagrams)."""
    head_dim = dim // heads
    scale = 1.0 / np.sqrt(head_dim)
    n = x.shape[1]

    def project(name):
        # Linear → (batch, N, D) → (batch, N, H, Dh) → (batch, H, N, Dh)
        p = QDense(dim, name=f"{prefix}_{name}",
                   kernel_quantizer=KQ, bias_quantizer=BQ)(x)
        p = QActivation(AQ, name=f"{prefix}_{name}_q")(p)
        p = Reshape((n, heads, head_dim), name=f"{prefix}_{name}_split")(p)
        return Permute((2, 1, 3), name=f"{prefix}_{name}_perm")(p)

    q, k, v = project("q"), project("k"), project("v")

    # Q·Kᵀ / sqrt(d)  (first MatMul + Scale)
    scores = QMatMul(transpose_b=True, scale=scale, name=f"{prefix}_qk")([q, k])
    scores = QActivation(SCQ, name=f"{prefix}_scores_q")(scores)

    # SoftMax over the key axis
    attn = Softmax(axis=-1, name=f"{prefix}_softmax")(scores)
    attn = QActivation(SQ, name=f"{prefix}_attn_q")(attn)

    # attn·V  (second MatMul)
    ctx = QMatMul(name=f"{prefix}_av")([attn, v])          # (batch, H, N, Dh)
    ctx = QActivation(AQ, name=f"{prefix}_ctx_q")(ctx)

    # Merge heads: (batch, H, N, Dh) → (batch, N, H, Dh) → (batch, N, D)
    ctx = Permute((2, 1, 3), name=f"{prefix}_merge_perm")(ctx)
    ctx = Reshape((n, dim), name=f"{prefix}_merge")(ctx)

    # Output projection (the top "Linear" in the MHA diagram)
    out = QDense(dim, name=f"{prefix}_proj",
                 kernel_quantizer=KQ, bias_quantizer=BQ)(ctx)
    return QActivation(AQ, name=f"{prefix}_proj_out")(out)

# %%
def encoder_block(x, dim, heads, mlp_hidden, idx):
    """ViT Transformer Encoder Block."""
    p = f"enc{idx}"

    # Norm → MHA → residual add
    h = LayerNormalization(epsilon=1e-6, name=f"{p}_ln1")(x)
    h = multi_head_attention(h, dim, heads, prefix=f"{p}_attn")
    x = Add(name=f"{p}_res1")([x, h]) # Residual

    # Norm → MLP → residual add
    h = LayerNormalization(epsilon=1e-6, name=f"{p}_ln2")(x)
    h = mlp_block(h, dim, mlp_hidden, prefix=f"{p}_mlp")
    x = Add(name=f"{p}_res2")([x, h]) # Residual
    return x

# %%
class TakeClassToken(Layer):
    """Slice out token 0 for the classification head.

    The model consumes *pre-embedded* tokens, so the learnable [class] token
    and positional embeddings are expected to be applied by host-side
    preprocessing before the sequence reaches this graph. Token 0 must be
    the class token. (A learnable CLS token would need a Concatenate here,
    which the AIE4ML backend currently can't map.)
    """

    def call(self, x):
        return x[:, 0]

# %%
def build_vit_tiny(
    seq_len=128,        # tokens per image, incl. the [class] token at index 0
                        # (ViT-Tiny reference @224/16: 14*14 patches + 1 = 197)
    embed_dim=192,      # ViT-Tiny
    heads=3,            # ViT-Tiny  → head_dim = 64
    depth=2,            # ViT-Tiny reference: 12
    mlp_hidden=None,    # defaults to 4 × embed_dim (ViT-Tiny: 768)
    num_classes=10,     # ViT-Tiny reference: 1000
    batch_size=1,
):
    assert embed_dim % heads == 0, "embed_dim must be divisible by heads"
    if mlp_hidden is None:
        mlp_hidden = 4 * embed_dim

    # (batch, seq_len, embed_dim) — pre-embedded token sequence (see TakeClassToken)
    inp = tf.keras.Input(batch_size=batch_size, shape=(seq_len, embed_dim), name='inp')
    x = QActivation(AQ, name="embed_q")(inp)

    # Transformer encoder stack
    for i in range(depth):
        x = encoder_block(x, embed_dim, heads, mlp_hidden, idx=i)

    # Classification head: LayerNorm → take [class] token → Dense
    x = LayerNormalization(epsilon=1e-6, name="head_ln")(x)
    x = TakeClassToken(name="cls_slice")(x)                      # (b, D)
    x = QDense(num_classes, name="head",
               kernel_quantizer=KQ, bias_quantizer=BQ)(x)
    out = QActivation(SCQ, name="output_quant")(x)

    return Model(inp, out, name="vit_tiny")

# %%
# Reduced config for AIE simulation.
# Full ViT-Tiny reference: SEQ_LEN=197 (224/16 → 14×14 patches + CLS), NUM_ENCODERS=12.
SEQ_LEN = 128
EMBED_DIM = 192
NUM_HEADS = 3                      # head_dim = EMBED_DIM // NUM_HEADS = 64
BATCH = 1
NUM_CLASSES = 10
NUM_ENCODERS = 1

model = build_vit_tiny(
    seq_len=SEQ_LEN,
    embed_dim=EMBED_DIM,
    heads=NUM_HEADS,
    depth=NUM_ENCODERS,
    num_classes=NUM_CLASSES,
    batch_size=BATCH,
)

model.compile(optimizer=Adam(1e-3), loss="mse")

model.summary()

# %%
plot_model(
    model,
    to_file=PROJECT_NAME + ".png",
    show_shapes=True,
    show_dtype=False,
    show_layer_names=True,
    rankdir="TB",   # vertical layout
)

model.save(PROJECT_NAME + ".h5")

# %%
# ---- Inference ----
# The model takes pre-embedded tokens, not raw images:
# a float32 tensor of shape (BATCH, SEQ_LEN, EMBED_DIM), token 0 = [class] token.
tokens = np.random.uniform(-1, 1, size=(BATCH, SEQ_LEN, EMBED_DIM)).astype(np.float32)

logits = model.predict(tokens)                       # (BATCH, NUM_CLASSES)
probs = tf.nn.softmax(logits, axis=-1).numpy()       # class probabilities
pred = int(np.argmax(probs, axis=-1)[0])
print("logits:", logits[0])
print("predicted class:", pred, "  p =", probs[0, pred])

# %%
# ---- Reloading the saved .h5 later ----
# The file contains custom + QKeras layers, so load_model needs custom_objects:
#
#   from qkeras.utils import _add_supported_quantized_objects
#   co = {}
#   _add_supported_quantized_objects(co)
#   co["QMatMul"] = QMatMul
#   co["TakeClassToken"] = TakeClassToken
#   model = tf.keras.models.load_model(PROJECT_NAME + ".h5", custom_objects=co)


