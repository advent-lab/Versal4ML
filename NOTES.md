## INSTALLATION:
python version 3.11
1. Clone aie4ml_advent Repo 
2. Create virtual env: python3.11 -m venv venv
3. Activate virtual env: source venv/bin/activate
4. Install the packages required: pip install -r requirements.txt 
5. Clone the hls4ml_advent repo inside aie4ml_advent: git clone https://github.com/kmhatre14/hls4ml_advent.git
6. Install the repo: pip install -e hls4ml_advent
7. Install aie4ml in the repo(in the directory): aie4ml pip install -e . 

## RUN:
1. Before activating the virtual env. Load environment variables for Advent - Rigel | VEK280: source env_source.sh advent_rigel (Due to similar variable names, activate it before)
2. Activate virtual env: source venv/bin/activate
3. Moved to the directory: cd transformer/mha_stepbystep/
4. Run: python mha_dot_ViT_size.py

## NOTE:
if issue with license while 
export XILINXD_LICENSE_FILE=2100@en4228283l.scai.dhcp.asu.edu if asked for license

---

## EMBEDDED DIMENSION SIZE:

In a Vision Transformer, the `EMBED_DIM` (model dimension $D$) is **not** determined by the pixels (**raw pixel count**), rather it is a choice made by the architect. Here is how the math transitions from pixels to that 192 dimension.

### 1. The Raw Patch Data
If you take a $16 \times 16$ patch with $3$ color channels (RGB), the total number of pixel values in that one patch is:
$$16 \times 16 \times 3 = 768 \text{ values}$$
This is the "raw" vector size.

### 2. The Linear Projection (The Bridge)
The model doesn't use those 768 pixels directly in the Transformer. Instead, it passes that raw vector through a **Linear Layer** (also called a Patch Embedding layer). 

This layer performs a matrix multiplication that "squashes" or "projects" the 768 pixels into the model's internal latent space.
*   **Input:** 768 (Raw pixels)
*   **Matrix Weight:** $(768 \times 192)$
*   **Output:** **192** (The `EMBED_DIM`)

### 3. Why 192?
The designers of **ViT-Tiny** chose **192** because:
*   **Efficiency:** 192 is much smaller than 768, making the model faster and requiring less memory.
*   **Attention Symmetry:** 192 is easily divisible by the number of heads ($192 / 3 = 64$).
*   **Information Density:** A Transformer doesn't need every single pixel to understand a patch; it just needs a compressed representation (an embedding) that captures the "essence" of what is in that $16 \times 16$ square.

### Summary of the Flow
1.  **Image:** $(3, 224, 224)$
2.  **Cut into 196 Patches:** Each patch is $(3, 16, 16)$.
3.  **Flattened Patch:** A vector of **768** pixels.
4.  **Linear Projection:** $\text{Vector}(768) \times \text{Weight}(768, 192) \rightarrow \text{Embedding}(192)$.
5.  **Transformer Input:** A sequence of 196 (plus the class token) vectors, each of size **192**.

> **Note:** For **ViT-Base**, 768 raw pixels are projected into a **768** dimension. In that specific case, the `EMBED_DIM` happens to match the pixel count, but for "Tiny" or "Small" versions, it is intentionally projected to a smaller number.

To build the projection layer a `Linear` layer or a `Conv2d` layer is used. (The `Conv2d` approach is actually the more common "trick" used in code).

---

## TODO:
    -[x] Take flattened patches as input
    -[x] Implement the ViT-Tiny model using QKeras
    -[x] Compile the model on the hardware
    -[ ] Compare the output
    -[ ] Run with actual ViT embedding dimension of 192, keeping the head 1 if possible. Keeping the head one since head value of 3 is not a multiple of 2
    -[ ] Run with actual ViT config: em_dim = 192, #head = 3 and seq_len = 197
    

## NOTE:
    - No class token and positional embedding as the goal is purely hardware-shape testing



| Variant	| Layers (L) | Embedding (D) |	Heads (H) | MLP Hidden | Params | FLOPs (G) |
| --- | --- | --- | --- | --- | --- | --- |
| ViT-Tiny | 12 | 192| 3 | 768 | 5.7 M | 1.3 |
| ViT-Small | 12 | 384 | 6 | 1536 | 22 M | 4.6 |
| ViT-Base | 12 | 768 | 12 | 3072 | 86 M | 17.6 |
    

https://github.com/erow/PoorViTs
https://www.emergentmind.com/topics/vit-small-tiny    