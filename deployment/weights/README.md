# Weights

The trained / exported / quantized weights are shipped directly in this directory:

| File | Stage | Produced by | Used by |
| --- | --- | --- | --- |
| `best.pt` | Pruned PyTorch weight (1.5× LAMP) | training | `export_onnx*.py` |
| `best.onnx` | ONNX export of `best.pt` | `export_onnx_compatible.py` | `amct_quantize.py` |
| `best_int8.om` | INT8 mixed-precision Ascend model | AMCT + ATC | `detect.py` / `cam_rtdetr_om.py` |

The scripts look for `weights/best.pt`, `weights/best.onnx`, and
`weights/best_int8.om` by default — already present in this directory.

> The on-device `best_int8.om` corresponds to the ONNX-compatible variant of SEFFN
> (the FFT operator cannot be exported to ONNX and is replaced by a spatial-domain
> approximation in `export_onnx_compatible.py`). See the deployment README for details.
