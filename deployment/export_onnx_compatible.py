# export_onnx_compatible.py
# 解决模型因 FFT 操作无法导出 ONNX 的问题
# 策略：导出时将 SpectralEnhancedFFN 替换为 ONNX 兼容版本
# 支持多 batch 导出

import os
import sys
from pathlib import Path

# ========== 自动切换到脚本所在目录 ==========
SCRIPT_DIR = Path(__file__).resolve().parent
os.chdir(SCRIPT_DIR)
print(f"  ✓ 工作目录: {SCRIPT_DIR}")

# ========== 禁用 Ultralytics 的网络请求 ==========
os.environ['YOLO_OFFLINE'] = '1'  # 离线模式
os.environ['ULTRALYTICS_OFFLINE'] = '1'  # 离线模式（新版本）
os.environ['HUB_ONLINE'] = '0'  # 禁用 Hub 在线功能

import warnings

warnings.filterwarnings('ignore', category=FutureWarning)

import torch
import torch.nn as nn
import torch.nn.functional as F

# 强制使用 CPU
torch.cuda.is_available = lambda: False

# ========== 补丁：彻底绕过 GitHub 下载检查 ==========
import ultralytics.utils.downloads as downloads_module


def _patched_attempt_download_asset(file, *args, **kwargs):
    """直接返回文件路径，跳过所有网络请求"""
    file = Path(file)
    if file.exists():
        return str(file)
    raise FileNotFoundError(f"本地文件不存在: {file}\n请检查路径是否正确，当前工作目录: {os.getcwd()}")


def _patched_get_github_assets(*args, **kwargs):
    """返回空结果，跳过 GitHub API 请求"""
    return '', []


downloads_module.attempt_download_asset = _patched_attempt_download_asset
downloads_module.get_github_assets = _patched_get_github_assets
print("  ✓ 已禁用 GitHub 下载检查")


class SpectralEnhancedFFN_ONNX(nn.Module):
    """
    ONNX 兼容版本的 SpectralEnhancedFFN

    原始模块在频域做通道调制：FFT → weight*x + bias → iFFT
    替代方案：在空间域使用全局特征调制来近似频域操作

    """

    def __init__(self, dim, ffn_expansion_factor, bias):
        super(SpectralEnhancedFFN_ONNX, self).__init__()

        hidden_features = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(
            hidden_features * 2, hidden_features * 2,
            kernel_size=3, stride=1, padding=2,
            groups=hidden_features * 2, bias=bias, dilation=2
        )
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

        # ============ 替代 FFT 的全局特征调制 ============
        # 方案：全局池化 + 通道注意力（类似 SE 模块）
        # 这可以捕获全局信息，近似频域的低频分量处理
        self.global_modulation = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden_features * 2, hidden_features * 2, 1, bias=True),
        )
        # 保留原始参数名以便加载权重（但这些权重在新架构中不直接使用）
        self.fft_channel_weight = nn.Parameter(torch.ones((1, hidden_features * 2, 1, 1)))
        self.fft_channel_bias = nn.Parameter(torch.zeros((1, hidden_features * 2, 1, 1)))

    def forward(self, x):
        x_dtype = x.dtype
        x = self.project_in(x)
        x = self.dwconv(x)

        # ============ ONNX 兼容的全局特征调制 ============
        # 替代原来的 FFT → 通道调制 → iFFT
        global_feat = self.global_modulation(x)
        # 使用 sigmoid 将全局特征转换为调制因子
        modulation = torch.sigmoid(global_feat)
        x = x * modulation

        x1, x2 = x.chunk(2, dim=1)
        x = F.silu(x1) * x2
        x = self.project_out(x.to(x_dtype))
        return x


class SpectralEnhancedFFN_ONNX_Simple(nn.Module):
    """
    更简单的 ONNX 兼容版本 - 直接跳过 FFT

    原理：直接在空间域应用通道级别的缩放，跳过频域变换
    优点：可以直接加载原始权重

    """

    def __init__(self, dim, ffn_expansion_factor, bias):
        super(SpectralEnhancedFFN_ONNX_Simple, self).__init__()

        hidden_features = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(
            hidden_features * 2, hidden_features * 2,
            kernel_size=3, stride=1, padding=2,
            groups=hidden_features * 2, bias=bias, dilation=2
        )
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

        # 保持与原始模块相同的参数（可直接加载权重）
        self.fft_channel_weight = nn.Parameter(torch.randn((1, hidden_features * 2, 1, 1)))
        self.fft_channel_bias = nn.Parameter(torch.randn((1, hidden_features * 2, 1, 1)))

    def forward(self, x):
        x_dtype = x.dtype
        x = self.project_in(x)
        x = self.dwconv(x)

        # ============ 简化版：跳过 FFT，直接空间域调制 ============
        # 原始: x = fft → weight*x + bias → ifft
        # 简化: x = weight*x + bias （在空间域直接应用）
        x = self.fft_channel_weight * x + self.fft_channel_bias

        x1, x2 = x.chunk(2, dim=1)
        x = F.silu(x1) * x2
        x = self.project_out(x.to(x_dtype))
        return x


def replace_spectral_ffn(model, replacement_class=SpectralEnhancedFFN_ONNX_Simple):
    """
    递归替换模型中所有的 SpectralEnhancedFFN 模块

    Args:
        model: 要修改的模型
        replacement_class: 替换用的类（默认使用简化版）

    Returns:
        替换的模块数量
    """
    replaced_count = 0

    for name, module in model.named_modules():
        if module.__class__.__name__ == 'SpectralEnhancedFFN':
            # 获取父模块和属性名
            parent = model
            attrs = name.split('.')
            for attr in attrs[:-1]:
                parent = getattr(parent, attr)

            # 创建新模块并复制权重
            old_module = getattr(parent, attrs[-1])

            # 从原模块推断参数
            dim = old_module.project_out.out_channels
            hidden_features = old_module.project_in.out_channels // 2
            ffn_expansion_factor = hidden_features / dim
            bias = old_module.project_in.bias is not None

            # 创建新模块
            new_module = replacement_class(dim, ffn_expansion_factor, bias)

            # 复制共享的权重
            new_module.project_in.load_state_dict(old_module.project_in.state_dict())
            new_module.dwconv.load_state_dict(old_module.dwconv.state_dict())
            new_module.project_out.load_state_dict(old_module.project_out.state_dict())

            # 对于简化版，还可以复制 fft 权重
            if hasattr(new_module, 'fft_channel_weight') and hasattr(old_module, 'fft_channel_weight'):
                new_module.fft_channel_weight.data = old_module.fft_channel_weight.data.clone()
                new_module.fft_channel_bias.data = old_module.fft_channel_bias.data.clone()

            # 替换模块
            setattr(parent, attrs[-1], new_module)
            replaced_count += 1
            print(f"  ✓ 替换模块: {name}")

    return replaced_count


def main():
    from ultralytics import RTDETR

    # ========== 配置 ==========
    PT_PATH = 'weights/best.pt'  # 训练得到的 .pt 权重（示例路径；仓库已在 weights/ 下提供 best.pt）
    USE_SIMPLE_VERSION = True  # True: 使用简化版（可加载原权重）; False: 使用全局调制版

    # 多 batch 配置
    # ⚠️ 昇腾 310B4 + AMCT 量化要求 batch=1；如部署到支持多 batch 的 910B 可调大
    BATCH_SIZE = 1  # 设置 batch size，1 表示单 batch
    DYNAMIC = False  # True: 动态 batch (让 Reshape 的 shape 参数变成动态的)
    IMGSZ = (640, 640)  # 输入图像尺寸

    print("=" * 60)
    print("PSD-RTDETR 模型 ONNX 导出工具")
    print("=" * 60)
    print(f"配置: batch_size={BATCH_SIZE}, dynamic={DYNAMIC}, imgsz={IMGSZ}")

    # 加载模型
    print(f"\n[1/4] 加载模型: {PT_PATH}")
    model = RTDETR(PT_PATH)

    # 替换 FFT 模块
    print(f"\n[2/4] 替换 SpectralEnhancedFFN 模块...")
    replacement_cls = SpectralEnhancedFFN_ONNX_Simple if USE_SIMPLE_VERSION else SpectralEnhancedFFN_ONNX
    print(f"      使用替换类: {replacement_cls.__name__}")

    count = replace_spectral_ffn(model.model, replacement_cls)
    print(f"      共替换 {count} 个模块")

    if count == 0:
        print("  ⚠️  警告：未找到 SpectralEnhancedFFN 模块，请检查模型结构")

    # 导出 ONNX
    print(f"\n[3/4] 导出 ONNX (batch={BATCH_SIZE}, dynamic={DYNAMIC})...")
    try:
        onnx_path = model.export(
            format='onnx',
            opset=16,
            simplify=True,
            dynamic=DYNAMIC,
            batch=BATCH_SIZE,
            imgsz=IMGSZ,
            device='cpu'
        )
        print(f"      ✅ ONNX 导出成功：{onnx_path}")
    except Exception as e:
        print(f"      ❌ 导出失败：{e}")
        return

    # 验证 ONNX
    print(f"\n[4/4] 验证 ONNX 模型...")
    import onnx
    model_onnx = onnx.load(onnx_path)
    print(f"      IR 版本: {model_onnx.ir_version}")
    print(f"      Opset 版本: {model_onnx.opset_import[0].version}")

    # 如果 IR > 8，自动修正（华为 Ascend 兼容性）
    if model_onnx.ir_version > 8:
        print(f"      ⚠️  IR 版本过高，自动降级到 8")
        model_onnx.ir_version = 8
        onnx.save(model_onnx, onnx_path)
        print(f"      ✅ IR 版本已修正")

    # 重命名文件（仅当 batch > 1 时加 _b{N} 后缀；batch=1 保持 best.onnx 文件名）
    if BATCH_SIZE > 1:
        import os
        directory, old_file_name = os.path.split(onnx_path)
        base_name = old_file_name.replace('.onnx', '')
        new_file_name = f'{base_name}_b{BATCH_SIZE}.onnx'
        new_file_path = os.path.join(directory, new_file_name)

        try:
            # 如果目标文件已存在，先删除
            if os.path.exists(new_file_path):
                os.remove(new_file_path)
            os.rename(onnx_path, new_file_path)
            onnx_path = new_file_path
            print(f"      ✅ 文件已重命名为: {new_file_path}")
        except Exception as e:
            print(f"      ⚠️  重命名失败: {e}")

    print("\n" + "=" * 60)
    print("导出完成！")
    print("=" * 60)

    batch_info = f" (batch={BATCH_SIZE})" if BATCH_SIZE > 1 else ""
    print(f"""
注意事项：
1. 由于替换了 SpectralEnhancedFFN 模块，推理精度可能有轻微下降
2. 建议在导出后用验证集测试 mAP，对比原始 PyTorch 推理结果
3. 多 batch 导出{batch_info}，适用于 910B 等支持 batch 推理的硬件

导出文件: {onnx_path}

""")


if __name__ == '__main__':
    main()