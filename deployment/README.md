# PSD-RTDETR — Ascend NPU Deployment

Deployment-side toolchain for **PSD-RTDETR** on the **Huawei Ascend NPU** (310B / Atlas 200I DK A2).
It takes a trained `.pt`, exports it to ONNX, quantizes it to INT8 with Huawei AMCT,
converts it to an `.om` with ATC, and runs the model on-device.
Reference task: the **Arrowhead2025** dataset (2 classes: `single`, `multiple`).

> Comments and console output in the scripts are in Chinese, matching the original codebase.

## Pipeline

```
best.pt ──export_onnx_compatible.py──▶ best.onnx ──amct_quantize.py──▶ *_deploy_model.onnx ──ATC──▶ best_int8.om
                                            ▲                                                            │
                                    prepare_calib_data.py                                  detect.py / cam_rtdetr_om.py
                                    (calib *.bin from images)
```

## Environment

| Component | Version (tested) |
| --- | --- |
| Board | Huawei Atlas 200I DK A2 (Ascend 310B, 20 TOPS INT8) |
| OS | Ubuntu 22.04.5 LTS |
| CANN | 8.0.0 (provides ATC) |
| Runtime | MindX SDK (`mindx.sdk`) |
| Quantization | Huawei AMCT (`amct_onnx`) |
| Export host | Python 3.10, `ultralytics==8.0.201`, `onnx` (CPU is sufficient) |

- `export_onnx*.py` and `prepare_calib_data.py` run on a normal CPU machine with `ultralytics` + `onnx`.
- `amct_quantize.py`, `detect.py`, `cam_rtdetr_om.py` require the
  Ascend host: `amct_onnx`, `mindx.sdk`, which only exist on the NPU device.

## Weights

The weights (`best.pt`, `best.onnx`, `best_int8.om`) ship with the repository in
[`weights/`](weights). See [`weights/README.md`](weights/README.md).

## Steps

### 1. Export ONNX

```bash
python export_onnx.py              # for a baseline RT-DETR without the FFT module
# or
python export_onnx_compatible.py   # for the full PSD-RTDETR (contains FFT)
```

PSD-RTDETR's SEFFN uses a 2D-FFT operator that **cannot be exported to ONNX** (and is not
supported by Ascend). `export_onnx_compatible.py` monkey-patches SEFFN with a spatial-domain
approximation, so **the released `best_int8.om` corresponds to this
approximation variant, not the exact paper model.** Use the plain `export_onnx.py` only for
models that do **not** contain FFT.

### 2. Prepare calibration data

```bash
python prepare_calib_data.py       # samples ~100 images → float32 .bin files
```

### 3. INT8 quantization (AMCT)

```bash
python amct_quantize.py \
    --model best.onnx \
    --data ../datasets/Arrowhead2025/calib_data \
    --output ./quantized \
    --iterations 100 \
    --input-size 640 640
```

This writes `./quantized/best_quantized.onnx_deploy_model.onnx` — only this
`*_deploy_model.onnx` goes on-device (the other outputs are intermediate).

### 4. ATC conversion (ONNX → .om) — **must run inside a CANN environment**

ATC ships with CANN and needs the target `soc_version`'s operator library, so it must run on
the Ascend host (not on a normal dev machine). The command used for the Ascend 310B4 board:

```bash
atc \
  --model=./quantized/best_quantized.onnx_deploy_model.onnx \
  --framework=5 \
  --output=best_int8 \
  --input_format=NCHW \
  --input_shape="images:1,3,640,640" \
  --soc_version=Ascend310B4 \
  --log=error \
  --precision_mode=allow_mix_precision
```

`--framework=5` = ONNX; `--precision_mode=allow_mix_precision` yields the INT8 mixed-precision `.om`.

### 5. Inference

```bash
python detect.py          # batch inference + visualization → runs/detect/
python cam_rtdetr_om.py   # USB-camera demo
```

## Important constraints

- **ONNX opset must be in [8, 16].** Export uses `opset=16`.
- **ONNX IR version must be ≤ 8.** Huawei AMCT calibration only accepts IR ≤ 8; the export
  scripts auto-downgrade `ir_version` to 8. The exact supported opset range also depends on
  your **CANN version** (8.0.0 here) — when reproducing on a different CANN, verify the range.
- **NMS is off by default** (`USE_NMS = False`). RT-DETR is end-to-end and emits 300
  already-deduplicated queries; filtering is just a confidence threshold (`CONF_THRES = 0.25`).
- **Keep preprocessing consistent between calibration and inference.** `prepare_calib_data.py`
  (calibration) and `detect.py` / `cam_rtdetr_om.py` (inference) all use the
  same pipeline: letterbox to 640×640 (pad value 114) → BGR→RGB → HWC→CHW → `/255`. INT8 accuracy
  depends on calibration and inference seeing the same input distribution, so use one identical
  pipeline for both. (For images already at 640×640, letterbox adds no padding and reduces to a plain resize.)

## Configuration

Most scripts are **config-by-constants**: edit the ALL-CAPS globals at the top of each file
(`MODEL_PATH`, `INPUT_PATH`, `LABEL_PATH`, `CONF_THRES`, …). The exception is `amct_quantize.py`,
which takes full CLI args (`argparse`).

Paths in the scripts are **example paths** — adjust them to your environment.

## Files

- `det_utils.py` — shared CV helpers (`letterbox`, `scale_coords`, `clip_coords`, NMS), imported by all inference scripts.
- `datasets/Arrowhead2025.txt` — class names, one per line (index = category id).
- `weights/` — the bundled `best.pt` / `best.onnx` / `best_int8.om` weights (see `weights/README.md`).
