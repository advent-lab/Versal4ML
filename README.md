<p align="center">
  <img src="docs/Versal4ML_logo.svg" alt="Versal4ML" width="400"/>
</p>

[![License](https://img.shields.io/badge/License-Apache_2.0-red.svg)](https://opensource.org/licenses/Apache-2.0)

# Versal4ML

**Versal4ML** is an end-to-end compiler that deploys a neural network on a heterogeneous **AMD Versal** device:
the **AI Engine (AIE) array** and the **programmable logic (PL)**. From one Keras or ONNX description it deploys a
complete design that builds with **AMD Vitis** and runs on the board.


Versal4ML builds on two open-source compilers:

- [`aie4ml`](https://github.com/dimdano/aie4ml), which compiles neural networks for the AIE array. Versal4ML extends
  it with the decomposition of multi-head attention and with a path to hardware.
- [`hls4ml`](https://github.com/fastmachinelearning/hls4ml), which provides the PL operators. Versal4ML integrates it
  so that single operators, subgraphs or whole models can be moved to the PL.

The decision to place each operator on the AIE array or on the PL is the user's choice.

## Three implementation styles

| Style | What runs where | How to select it |
| --- | --- | --- |
| AIE-only | every operator on the AIE array | `target='hardware'`, no layer marked for the PL |
| Hybrid AIE+PL | you choose per layer | `target='hardware'` and `run_on = 'pl'` on the chosen layers |
| PL-only | the whole model as one PL kernel | `target='pl'` |


## What Versal4ML generates

For one model and one configuration, the Versal4ML project contains:

- **AIE kernels and graph** for the operators placed on the AIE array.
- **PL kernels** (HLS, from hls4ml) for the operators placed on the PL.
- **Integration kernels**:
  - model I/O kernels that move data between DRAM and the design;
  - AIE-PL interface kernels that carry data between the AIE array and the PL kernels.
- **A host application** (XRT) and the **system configuration** (stream connections, clocks).
- **A Makefile** that runs the whole flow: AIE compile, HLS, link, host build and packaging.
- **Timing instrumentation** in the PL that measures latency and throughput on the board.


## Current support

- **Models:** multilayer perceptrons and transformer encoders (multi-head attention, layer normalization, MLP block,
  residual connections).
- **On the AIE array:** Dense, matrix products, element-wise Add, quantized LayerNorm, quantized Softmax (a calibrated
  surrogate), and the data-movement operators.
- **On the PL:** Dense, Softmax and LayerNorm as single operators, a group of consecutive layers, or the whole model.
- **Frontends:** Keras / QKeras through hls4ml, and ONNX. The placement of layers on the PL is set in the hls4ml
  configuration.
- **Data type:** 8-bit integer tensors; the model has to be quantized (for example with QKeras).
- **Devices:** the hardware flow is developed and tested on the **VEK280** (AIE-ML, `xilinx_vek280_base_202520_1`).

## Prerequisites

- AMD Vitis 2025.2 with a valid AIE tools license.
- Python 3.10+.
- hls4ml (see Installation).

## Installation

```bash
git clone <repository-url> Versal4ML
cd Versal4ML
python3 -m venv venv
source venv/bin/activate
pip install -e .
pip install -r requirements.txt
```

## Knobs

| Setting | Where | Effect |
| --- | --- | --- |
| Partition | `cfg['LayerName'][<layer>]['run_on'] = 'pl'` | moves that operator to the PL |
| AIE parallelism | `cas_num`, `cas_length` per layer | AIE cores of a layer: parallel cascades and cascade length |
| PL parallelism | `pl_reuse_factor` per layer | hls4ml reuse factor of the PL kernel (1 = fully parallel) |
| Implementation style | `target` | AIE simulation project, AIE + PL hardware design, or whole model on the PL |
| Batch | `batch_size` | rows per inference |

