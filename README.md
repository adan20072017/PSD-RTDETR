# PSD-RTDETR

**PSD-RTDETR: A Lightweight Real-Time Detection Transformer for Wild Arrowhead Weed Identification in Paddy Fields with Edge Deployment on Ascend NPU**

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)

> Lingzhen Meng, Yixiao Li, Hangbiao Ke, Tongyu Xu, Zhonghui Guo\*, Fenghua Yu\*
>
> Shenyang Agricultural University

This repository accompanies the paper and provides everything needed to reproduce the
method and its on-device deployment, organized into two parts:

| Directory | Role | Runs on |
| --- | --- | --- |
| [`training/`](training) | The **PSD-RTDETR method** — the three proposed modules (PCGLU, SEFFN, DSFD), model config, integration guide, and training script. | GPU workstation |
| [`deployment/`](deployment) | The **Ascend NPU deployment toolchain** — ONNX export, INT8 quantization (AMCT), ATC conversion, and on-device inference. | Huawei Ascend NPU |

## Resources

- **Dataset — Arrowhead2025:** <https://opendatalab.org.cn/Adan-Lab/Arrowhead2025>
  (2 classes: `single`, `multiple`)
- **Weights:** shipped in this repository under [`deployment/weights/`](deployment/weights) — no separate download needed.
  - `best.pt` — pruned (1.5× LAMP) PyTorch weight
  - `best.onnx` — ONNX export of `best.pt`
  - `best_int8.om` — INT8 mixed-precision model for the Ascend 310B board

## End-to-end pipeline

```
[ training/ ]                                  [ deployment/ ]

RTDETR-R18
   │  + 3 modules (PCGLU, SEFFN, DSFD)
   ▼
PSD-RTDETR
   │  1.5× LAMP pruning + fine-tune
   ▼
best.pt ──▶ best.onnx ──▶ *_deploy_model.onnx ──▶ best_int8.om ──▶ detect.py / cam_rtdetr_om.py
        export        AMCT INT8          ATC (CANN env)       Ascend NPU
```

1. **Train** (`training/`): integrate the modules into Ultralytics and train PSD-RTDETR, then apply 1.5× LAMP pruning → `best.pt`.
2. **Export** (`deployment/`): `best.pt` → ONNX. Because SEFFN uses an FFT operator that ONNX/Ascend cannot export, use `export_onnx_compatible.py`, which replaces it with a spatial-domain approximation (~0.5–1.5% mAP).
3. **Quantize** (`deployment/`): `amct_quantize.py` runs Huawei AMCT INT8 calibration → `*_deploy_model.onnx`.
4. **ATC** (`deployment/`): convert the deploy ONNX to `best_int8.om` with Huawei's `atc` (must run inside a CANN environment).
5. **Infer** (`deployment/`): run `best_int8.om` on the Ascend NPU (`detect.py`, `cam_rtdetr_om.py`).

See [`deployment/README.md`](deployment/README.md) for exact commands and the
opset / IR-version constraints that the Ascend board requires.

## Experimental environment

| Configuration | Training environment | Deployment environment |
| --- | --- | --- |
| Platform | High-performance computing server | Huawei Atlas 200I DK A2 |
| Processor | Intel Xeon Platinum 8468 (32 cores) | Ascend 310B (4-core ARM) |
| Computing power | NVIDIA RTX 5000 Ada ×3 (32 GB) | 20 TOPS (INT8) |
| Memory | 376 GB | 12 GB |
| Operating system | Linux | Ubuntu 22.04.5 LTS |
| Software stack | Python 3.10 / PyTorch 2.7.0 / CUDA 12.6 | CANN 8.0.0 / ATC / MindX SDK |

## Citation

```bibtex
@article{meng2026psdrtdetr,
  title={PSD-RTDETR: A lightweight real-time detection Transformer for wild arrowhead weed identification in paddy fields with edge deployment on Ascend NPU},
  author={Meng, Lingzhen and Li, Yixiao and Ke, Hangbiao and Xu, Tongyu and Guo, Zhonghui and Yu, Fenghua},
  journal={Artificial Intelligence in Agriculture},
  year={2026},
  note={Under review}
}
```

## Acknowledgements

This research was supported by the National Natural Science Foundation of China
General Program (32572182). The method builds upon
[RT-DETR](https://github.com/lyuwenyu/RT-DETR) and
[Ultralytics](https://github.com/ultralytics/ultralytics), and uses
[Torch-Pruning](https://github.com/VainF/Torch-Pruning) for LAMP structured pruning.

## License

Licensed under the [AGPL-3.0 License](LICENSE), consistent with the Ultralytics
framework it builds upon.

### Follow Us

Scan the QR code to follow our WeChat official account for our latest research updates.

<img src="training/figures/Adan-Lab.jpg" alt="WeChat QR Code" width="200" />
