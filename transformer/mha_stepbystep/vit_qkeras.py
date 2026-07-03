# %%
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Layer, Add, Softmax, LayerNormalization, Reshape, Permute,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.initializers import RandomNormal

from qkeras import QConv2D, QDense, QActivation, quantized_bits, quantized_relu

import hls4ml
from keras.utils import plot_model

# %%
np.random.seed(42)
tf.random.set_seed(42)

# %%
SEQ_LEN = 128
EMBED_DIM = 192
NUM_HEADS = 3
HEAD_DIM = 64                      # NUM_HEADS * HEAD_DIM == EMBED_DIM
BATCH = 1
ITERS = 4
PLATFORM = 'xilinx_vek280_base_202520_1'

PROJECT_NAME = 'ViT_Transformer_qkeras'

SCALE = 1.0 / np.sqrt(HEAD_DIM)

# %% [markdown]
# # Build a Quantized ViT-Tiny (QKeras)
# We build a **Vision Transformer (ViT-Tiny)** using the QKeras functional API.
# Weighted layers (patch projection, Q/K/V, MLP, classifier) are quantized `QConv2D`/`QDense`.
# The transformer math maps onto the AIE4ML op library:
#   * **MatMul**      → `QMatMul` (Q·Kᵀ and attn·V, the two purple MatMul blocks)
#   * **Softmax**     → `keras.layers.Softmax` (green SoftMax block)
#   * **LayerNorm**   → `keras.layers.LayerNormalization` (yellow Norm blocks)
#   * **Elementwise** → `keras.layers.Add` (the residual `+` in the encoder)
# ViT-Tiny reference config: embed_dim=192, heads=3, head_dim=64, depth=12, mlp=768.
# Depth-12 at 224×224 is very large to *simulate* on AIE, so the defaults below use a
# reduced image/depth. Bump them back to the reference values for the full model.

# %%
# ---- Shared quantizers (keep consistent with the rest of the tutorial) ----
KQ = quantized_bits(8, 0, alpha=1)   # kernels
BQ = quantized_bits(8, 2, alpha=1)   # biases
AQ = quantized_bits(8, 2)            # generic activations (signed)
SQ = quantized_bits(8, 0)            # softmax output activations (in [0, 1])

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
    scores = QActivation(AQ, name=f"{prefix}_scores_q")(scores)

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
    """Slice out the class token (index 0) used by the MLP classification head."""

    def call(self, x):
        return x[:, 0]

# %%
def build_vit_tiny(
    image_size=32,      # ViT-Tiny reference: 224
    patch_size=16,
    channels=3,
    embed_dim=192,      # ViT-Tiny
    heads=3,            # ViT-Tiny  → head_dim = 64
    depth=2,            # ViT-Tiny reference: 12
    mlp_hidden=4*EMBED_DIM,     # ViT-Tiny  (4 × embed_dim)
    num_classes=10,     # ViT-Tiny reference: 1000
):
    assert image_size % patch_size == 0, "image_size must be divisible by patch_size"
    assert embed_dim % heads == 0, "embed_dim must be divisible by heads"
    grid = image_size // patch_size
    num_patches = grid * grid


    # (BATCH, SEQ_LEN, EMBED_DIM) — sequence of tokens
    inp = tf.keras.Input(batch_size=BATCH, shape=(SEQ_LEN, EMBED_DIM), name='inp')
    x = QActivation(AQ, name="embed_q")(inp)

    # Transformer encoder stack
    for i in range(depth):
        x = encoder_block(x, embed_dim, heads, mlp_hidden, idx=i)

    # Classification head: LayerNorm → take [class] token → Dense
    x = LayerNormalization(epsilon=1e-6, name="head_ln")(x)
    x = TakeClassToken(name="cls_slice")(x)                      # (b, D)
    x = QDense(num_classes, name="head",
               kernel_quantizer=KQ, bias_quantizer=BQ)(x)
    out = QActivation(quantized_bits(8, 2), name="output_quant")(x)

    return Model(inp, out, name="vit_tiny")

# %%
# Reduced config for AIE simulation; raise to the reference values for full ViT-Tiny.
IMAGE_SIZE = 32
PATCH_SIZE = 16
CHANNELS = 3
NUM_CLASSES = 10

model = build_vit_tiny(
    image_size=IMAGE_SIZE,
    patch_size=PATCH_SIZE,
    channels=CHANNELS,
    num_classes=NUM_CLASSES,
    depth=2,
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


