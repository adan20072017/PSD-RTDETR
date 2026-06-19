# PSD-RTDETR

**PSD-RTDETR: A Lightweight Real-Time Detection Transformer for Wild Arrowhead Weed Identification in Paddy Fields with Edge Deployment on Ascend NPU**

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](../LICENSE)

> Lingzhen Meng, Yixiao Li, Hangbiao Ke, Tongyu Xu, Zhonghui Guo*, Fenghua Yu*
>
> Shenyang Agricultural University

## Highlights

PSD-RTDETR improves [RT-DETR-R18](https://github.com/lyuwenyu/RT-DETR) with three synergistic modules along the feature flow direction of **"extraction → interaction → fusion"**:

- A partial-gated backbone module cuts parameters by 22.5% with no accuracy loss.
- Spectral frequency modulation in the encoder sharpens crop-weed discrimination.
- Channel-grouped adaptive fusion substantially boosts dense small-target recall.
- Two-stage compression achieves 4.25× size reduction with 10.87 FPS on NPU edge.

## Architecture

<p align="center">
  <img src="figures/PSD-RTDETR.jpg" width="90%" alt="PSD-RTDETR Architecture">
</p>


<details>
<summary>Data flow</summary>

```python
Input (3, 640, 640)
  → ConvNormLayer stem (→ 64ch) → MaxPool (P2/4)
  → 4× Blocks with PCGLU → P3/8, P4/16, P5/32
  → Conv 1×1 input projection (→ 256ch)
  → AIFI_SEFFN transformer encoder (spectral FFN + 2D sincos positional encoding)
  → 2× DSFD multi-scale fusion with RepC3 refinement
  → RTDETRDecoder (3 deformable decoder layers, 300 queries, 8 heads)
```

</details>

## Module Details

### PCGLU — Lightweight Backbone Block

<p align="center">
  <img src="figures/PCGLU.jpg" width="70%" alt="PCGLU Module">
</p>



Replaces the standard ResNet BasicBlock with combined PConv (1/4 channel partial convolution for spatial mixing) + CGLU (gated linear unit for channel mixing). Compresses backbone parameters from 19.87M to 15.40M and GFLOPs from 56.9 to 46.2.

### SEFFN — Spectral Enhanced Feed-Forward Network

<p align="center">
  <img src="figures/SEFFN.jpg" width="70%" alt="SEFFN Module">
</p>



Replaces the standard MLP FFN in the AIFI encoder with an FFT-based spectral network. Dilated depthwise convolution captures local features, while 2D FFT with learnable frequency-domain weights enables global spatial structure modeling. **+1.35 pp mAP@50 with negligible overhead.**

### DSFD — Dimension-Aware Selective Fusion Decoder

<p align="center">
  <img src="figures/DSFD.jpg" width="70%" alt="DSFD Module">
</p>



Three-input multi-scale fusion module. Divides features into 4 channel groups and applies Bag (Boundary-Aware Guided) soft-gating attention per group. Deployed at two fusion nodes forming a "focusing → diffusion" information flow. **+2.06 pp mAP@50, +2.02 pp Recall.**

## Ablation Study

|   Models    |   mAP@50   | mAP@50-95  |     P      |     R      |     F1     |    APs     |    APm     |    APl     | Param | GFLOPs |
| :---------: | :--------: | :--------: | :--------: | :--------: | :--------: | :--------: | :--------: | :--------: | :---: | :----: |
|  Baseline   | 82.34±0.30 | 66.88±0.64 | 78.54±1.74 | 78.71±0.75 | 78.46±0.60 | 70.70±0.88 | 66.16±0.70 | 63.26±1.73 | 19.87 |  56.9  |
|    PCGLU    | 83.16±0.32 | 67.03±0.70 | 78.51±1.07 | 78.31±1.31 | 78.19±0.98 | 71.64±0.75 | 66.92±0.47 | 62.67±0.91 | 15.40 |  46.2  |
|    SEFFN    | 83.69±0.40 | 67.48±0.39 | 78.61±1.54 | 80.63±0.97 | 79.26±0.26 | 71.58±0.89 | 67.40±0.62 | 63.27±1.41 | 19.75 |  56.8  |
|    DSFD     | 84.40±0.21 | 68.23±0.36 | 76.93±1.24 | 80.73±0.60 | 78.28±0.57 | 72.68±0.69 | 68.44±0.29 | 63.53±2.68 | 21.17 |  63.4  |
| PCGLU+SEFFN | 84.06±0.49 | 67.54±0.42 | 80.15±1.35 | 78.53±1.31 | 78.97±0.41 | 72.09±0.54 | 67.72±0.57 | 62.31±1.38 | 15.28 |  46.1  |
| PCGLU+DSFD  | 84.72±0.38 | 68.65±0.25 | 80.48±1.17 | 78.98±0.70 | 79.50±0.99 | 72.71±0.29 | 68.34±0.25 | 62.73±1.42 | 16.70 |  52.6  |
| SEFFN+DSFD  | 85.01±0.19 | 68.46±0.32 | 78.19±1.01 | 80.40±1.57 | 78.52±0.48 | 72.28±0.74 | 68.27±0.46 | 62.66±1.18 | 21.05 |  63.3  |
| PSD-RTDETR  | 85.56±0.21 | 69.50±0.51 | 78.07±0.57 | 80.75±0.94 | 79.10±0.61 | 73.34±0.89 | 69.01±0.66 | 64.61±0.89 | 16.58 |  52.5  |

## Quick Start

### Installation

```bash
git clone https://github.com/adan20072017/PSD-RTDETR.git
cd PSD-RTDETR/training
pip install -r requirements.txt
```

### Dataset & Weights

- **Dataset (Arrowhead2025):** <https://opendatalab.org.cn/Adan-Lab/Arrowhead2025>
  (see [`datasets/example.yaml`](datasets/example.yaml) for the config format).
- **Pretrained weights:** bundled in [`../deployment/weights/`](../deployment/weights)
  (`best.pt` = pruned PyTorch weight used in the paper).

For exporting `best.pt` to ONNX, INT8 quantization (Huawei AMCT), ATC conversion,
and on-device inference on the Ascend NPU, see [`../deployment`](../deployment).

### Integration into Ultralytics

The proposed modules need to be registered into the Ultralytics framework. See [**docs/integration.md**](docs/integration.md) for step-by-step instructions.

### Training

```python
from ultralytics import RTDETR

model = RTDETR('ultralytics/cfg/models/PSD-RTDETR.yaml')
model.train(data='your_dataset.yaml', epochs=200, batch=8, device='0')
```

Or use the provided script:

```bash
python train.py
```

### Model Compression (Pruning)

After training PSD-RTDETR to convergence, the model is compressed with **structured
pruning** using [Torch-Pruning](https://github.com/VainF/Torch-Pruning) and the
**LAMP (Layer-Adaptive Magnitude-based Pruning)** importance criterion
(`tp.importance.LAMPImportance`). The model is pruned to a target **1.5× speed-up**
(i.e. ~1.5× FLOPs reduction), and the pruned network is then **fine-tuned** to recover accuracy.

The workflow:

1. Wrap the trained model in a Torch-Pruning pruner with the LAMP importance and a
   target speed-up of 1.5×.
2. Run the pruning step to physically remove channels and obtain a smaller network.
3. Fine-tune the pruned model on the dataset with the same training settings as above
   until the accuracy is recovered.

The released **`best.pt`** in
[`../deployment/weights/`](../deployment/weights) is this **pruned and
fine-tuned** weight — it is the model that is subsequently exported, quantized, and
deployed (see [`../deployment`](../deployment)).

### Key Training Settings

| Parameter | Value | Note |
|-----------|-------|------|
| `optimizer` | AdamW | |
| `lr0` | 0.0001 | |
| `batch` | 8 | |
| `amp` | False | RT-DETR produces NaN with AMP |
| `warmup_epochs` | 2000 | Iterations, not epochs |
| `mosaic` | 0.0 | |

## Citation & License

See the [top-level README](../README.md#citation) for the BibTeX citation and
acknowledgements. This project is licensed under the [AGPL-3.0 License](../LICENSE),
consistent with the Ultralytics framework it builds upon.
