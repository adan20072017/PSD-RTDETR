# export_onnx.py
import os, warnings
warnings.filterwarnings('ignore', category=FutureWarning)
import torch
torch.cuda.is_available = lambda: False  # 强制CPU

from ultralytics import RTDETR

PT_PATH = 'weights/best.pt'   # 训练得到的 .pt 权重（示例路径；仓库已在 weights/ 下提供 best.pt）

def main():
    model = RTDETR(PT_PATH)
    onnx_path = model.export(
        format='onnx',
        opset=16,
        simplify=True,
        dynamic=False,
        imgsz=(640, 640),
        device='cpu'
    )
    print(f"\n✅ ONNX 导出成功：{onnx_path}")

    # 验证并确保 IR 版本正确，执行量化校准需要 <= 8
    import onnx
    model_onnx = onnx.load(onnx_path)
    print(f"IR 版本: {model_onnx.ir_version}")
    print(f"Opset 版本: {model_onnx.opset_import[0].version}")

    # 如果 IR > 8，自动修正
    if model_onnx.ir_version > 8:
        print(f"⚠️  IR 版本过高，自动降级到 8")
        model_onnx.ir_version = 8
        fixed_path = onnx_path.replace('.onnx', '_ir8.onnx')
        onnx.save(model_onnx, fixed_path)
        print(f"✅ 已保存修正版本: {fixed_path}")

if __name__ == '__main__':
    main()
