#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AMCT ONNX 模型量化脚本 - 适配华为昇腾 NPU
支持 RT-DETR 等目标检测模型的 INT8 量化
支持图片和 .bin 预处理数据
"""

# ============================================================
# 配置区域 - 可直接修改以下参数
# ============================================================

# 基础路径 (所有相对路径都基于此目录)
BASE_PATH = "weights"

# 模型路径 (相对于 BASE_PATH，或使用绝对路径)
MODEL_PATH = "best.onnx"

# 校准数据集目录路径 (相对于 BASE_PATH，或使用绝对路径；示例路径)
CALIB_DATA_PATH = "../datasets/Arrowhead2025/calib_data"

# 输出目录 (相对于 BASE_PATH，或使用绝对路径)
OUTPUT_DIR = "quantized"

# 校准迭代次数 (建议 50-200)
ITERATIONS = 100

# 输入尺寸 (height, width)
INPUT_SIZE = (640, 640)

# 跳过量化的层 (列表，例如 ['layer1', 'layer2'])
SKIP_LAYERS = []

# 是否启用激活偏移
ACTIVATION_OFFSET = True

# 是否显示详细日志 (设为 False 可隐藏 AMCT 的 INFO 日志)
VERBOSE = False

# ============================================================
# 以下为代码实现部分
# ============================================================

import os
import sys
import argparse
import logging
import warnings
import numpy as np
from pathlib import Path
from tqdm import tqdm
import cv2

import onnxruntime as ort


def setup_logging(verbose=True):
    """
    配置日志级别

    Args:
        verbose: 是否显示详细日志
    """
    if not verbose:
        # 抑制 AMCT 的 INFO 日志
        logging.getLogger('amct_onnx').setLevel(logging.WARNING)
        logging.getLogger('AMCT').setLevel(logging.WARNING)

        # 抑制所有 amct 相关的日志
        for name in logging.root.manager.loggerDict:
            if 'amct' in name.lower():
                logging.getLogger(name).setLevel(logging.WARNING)

        # 设置根日志级别
        logging.basicConfig(level=logging.WARNING)

        # 抑制 onnxruntime 警告
        ort.set_default_logger_severity(3)  # 3 = ERROR
    else:
        logging.basicConfig(level=logging.INFO)


def resolve_path(path, base_path):
    """
    解析路径，支持相对路径和绝对路径

    Args:
        path: 输入路径
        base_path: 基础路径

    Returns:
        str: 解析后的绝对路径
    """
    path = Path(path)
    if path.is_absolute():
        return str(path)
    else:
        return str(Path(base_path) / path)


def check_onnx_batch_size(model_path):
    """
    检查 ONNX 模型的 batch size 配置

    Args:
        model_path: ONNX 模型路径

    Returns:
        tuple: (batch_size, is_dynamic)
    """
    try:
        import onnx
        model = onnx.load(model_path)

        # 获取输入形状
        input_shape = model.graph.input[0].type.tensor_type.shape
        batch_dim = input_shape.dim[0]

        # 检查是否是动态维度
        if batch_dim.dim_param:  # 动态维度有参数名
            return batch_dim.dim_param, True
        else:
            return batch_dim.dim_value, False

    except Exception as e:
        print(f"[WARNING] 无法检查模型 batch size: {e}")
        return None, None


def get_bin_batch_size(bin_path, input_size):
    """
    从 .bin 文件推断 batch size

    Args:
        bin_path: .bin 文件路径
        input_size: 输入尺寸 (H, W)

    Returns:
        int: 推断的 batch size
    """
    h, w = input_size
    data = np.fromfile(str(bin_path), dtype=np.float32)
    single_image_size = 3 * h * w

    if data.size % single_image_size == 0:
        return data.size // single_image_size
    return None


# 导入 amct（在设置日志后）
import amct_onnx as amct


def create_amct_session(model_path, verbose=True):
    """
    创建带 AMCT 自定义算子的 onnxruntime 会话

    Args:
        model_path: ONNX 模型路径
        verbose: 是否显示详细信息

    Returns:
        ort.InferenceSession: 配置好的推理会话
    """
    import amct_onnx

    # 查找 AMCT 自定义算子库
    pkg_dir = os.path.dirname(amct_onnx.__file__)
    custom_op_lib = os.path.join(pkg_dir, 'custom_op', 'libamct_onnx_ops.so')

    if not os.path.exists(custom_op_lib):
        raise FileNotFoundError(
            f"找不到 AMCT 自定义算子库:\n{custom_op_lib}\n"
            "请确认 amct_onnx_op 已正确编译安装"
        )

    if verbose:
        print(f"[INFO] 加载自定义算子库: {custom_op_lib}")

    # 创建会话选项并注册自定义算子
    so = ort.SessionOptions()
    so.register_custom_ops_library(custom_op_lib)

    # 设置优化级别
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC

    # 控制日志级别
    if not verbose:
        so.log_severity_level = 3  # ERROR

    # 创建会话
    sess = ort.InferenceSession(
        model_path,
        sess_options=so,
        providers=['CPUExecutionProvider']
    )

    return sess


def load_bin_data(bin_path, input_size, expected_batch=None):
    """
    从 .bin 文件加载预处理数据

    Args:
        bin_path: .bin 文件路径
        input_size: 输入尺寸 (H, W)
        expected_batch: 期望的 batch size (None 表示自动推断)

    Returns:
        np.ndarray: 加载的数据 [B, 3, H, W]
    """
    h, w = input_size

    try:
        # 使用 numpy fromfile 加载
        data = np.fromfile(str(bin_path), dtype=np.float32)
        single_image_size = 3 * h * w

        # 自动推断 batch size
        if data.size % single_image_size == 0:
            batch_size = data.size // single_image_size
            data = data.reshape(batch_size, 3, h, w)

            # 如果有期望的 batch size，检查是否匹配
            if expected_batch is not None and batch_size != expected_batch:
                print(f"[WARNING] .bin 文件 batch={batch_size}，但模型期望 batch={expected_batch}")

            return data
        else:
            raise ValueError(
                f".bin 文件大小 {data.size} 不是单图大小 {single_image_size} 的整数倍"
            )

    except Exception as e:
        pass

    try:
        # 方式2: 使用 numpy.load
        data = np.load(str(bin_path))
        if len(data.shape) == 3:  # CHW
            data = np.expand_dims(data, axis=0)
        return data
    except Exception as e:
        pass

    try:
        # 方式3: 使用 pickle 加载
        import pickle
        with open(bin_path, 'rb') as f:
            data = pickle.load(f)
        if isinstance(data, np.ndarray):
            if len(data.shape) == 3:
                data = np.expand_dims(data, axis=0)
            return data
    except Exception as e:
        pass

    raise ValueError(f"无法加载 .bin 文件: {bin_path}")


def load_calibration_data(data_path, num_images, verbose=True):
    """
    加载校准数据集（支持图片和 .bin 文件）

    Args:
        data_path: 校准数据目录路径
        num_images: 需要加载的数据数量
        verbose: 是否显示详细信息

    Returns:
        tuple: (数据文件列表, 数据类型 'bin'/'image')
    """
    data_path = Path(data_path)

    if not data_path.exists():
        raise FileNotFoundError(f"校准数据路径不存在: {data_path}")

    # 先尝试查找 .bin 文件
    bin_files = sorted(data_path.glob('*.bin'))

    if len(bin_files) > 0:
        if verbose:
            print(f"[INFO] 检测到 .bin 预处理数据文件")
        data_files = bin_files[:num_images]
        if verbose:
            print(f"[INFO] 找到 {len(data_files)} 个校准数据文件")
        return data_files, 'bin'

    # 如果没有 .bin 文件，查找图片
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(data_path.glob(f'*{ext}'))
        image_files.extend(data_path.glob(f'*{ext.upper()}'))

    image_files = sorted(image_files)[:num_images]

    if len(image_files) == 0:
        raise ValueError(f"在 {data_path} 中没有找到图片或 .bin 文件")

    if verbose:
        print(f"[INFO] 找到 {len(image_files)} 张校准图片")
    return image_files, 'image'


def preprocess_image(image_path, input_size=(640, 640)):
    """
    预处理图片，适配 RT-DETR 输入格式

    Args:
        image_path: 图片路径
        input_size: 模型输入尺寸 (H, W)

    Returns:
        np.ndarray: 预处理后的图片 [1, 3, H, W]
    """
    # 读取图片
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"无法读取图片: {image_path}")

    # BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize (注意：cv2.resize 参数是 (width, height))
    img = cv2.resize(img, (input_size[1], input_size[0]))

    # 归一化到 [0, 1]
    img = img.astype(np.float32) / 255.0

    # HWC to CHW
    img = np.transpose(img, (2, 0, 1))

    # 添加 batch 维度
    img = np.expand_dims(img, axis=0)

    return img


def quantize_model(model_path, calib_data_path, output_dir, iterations,
                   input_size=(640, 640), skip_layers=None, activation_offset=True,
                   verbose=True):
    """
    执行模型量化的主函数

    Args:
        model_path: 原始 ONNX 模型路径
        calib_data_path: 校准数据集路径
        output_dir: 输出目录
        iterations: 校准迭代次数
        input_size: 输入图片尺寸
        skip_layers: 跳过量化的层列表
        activation_offset: 是否启用激活偏移
        verbose: 是否显示详细日志
    """
    if skip_layers is None:
        skip_layers = []

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 获取模型文件名（不含扩展名）作为输出前缀
    model_name = Path(model_path).stem

    # 定义输出文件路径
    config_path = os.path.join(output_dir, 'config.json')
    modified_model = os.path.join(output_dir, f'{model_name}_modified.onnx')
    quantized_model = os.path.join(output_dir, f'{model_name}_quantized.onnx')
    record_file = os.path.join(output_dir, 'record.txt')

    # 检查模型的 batch size
    print("\n" + "=" * 60)
    print("预检查: 分析模型配置")
    print("=" * 60)

    model_batch, is_dynamic = check_onnx_batch_size(model_path)
    if model_batch is not None:
        if is_dynamic:
            print(f"[INFO] 模型 batch 维度: 动态 (参数名: {model_batch})")
        else:
            print(f"[INFO] 模型 batch 维度: 固定为 {model_batch}")
            if model_batch > 1:
                print(f"[WARNING] 模型 batch={model_batch}，RT-DETR decoder 可能不支持 batch>1")
                print(f"[WARNING] 如果校准失败，建议重新导出 batch=1 的模型")

    # 检查校准数据的 batch size
    data_files, data_type = load_calibration_data(calib_data_path, 1, verbose=False)
    if data_type == 'bin' and len(data_files) > 0:
        data_batch = get_bin_batch_size(data_files[0], input_size)
        if data_batch:
            print(f"[INFO] 校准数据 batch size: {data_batch}")
            if model_batch and not is_dynamic and data_batch != model_batch:
                print(f"[ERROR] 数据 batch={data_batch} 与模型 batch={model_batch} 不匹配!")
                print(f"[ERROR] 请确保校准数据和模型的 batch size 一致")

    print("\n" + "=" * 60)
    print("第一步: 创建量化配置")
    print("=" * 60)

    # 创建量化配置文件
    amct.create_quant_config(
        config_file=config_path,
        model_file=model_path,
        skip_layers=skip_layers,
        batch_num=1,
        activation_offset=activation_offset,
        config_defination=None,
    )

    print(f"[SUCCESS] 量化配置已生成: {config_path}")

    print("\n" + "=" * 60)
    print("第二步: 生成量化感知模型")
    print("=" * 60)

    # 插入量化节点，生成修改后的模型
    amct.quantize_model(
        config_file=config_path,
        model_file=model_path,
        modified_onnx_file=modified_model,
        record_file=record_file
    )

    print(f"[SUCCESS] 量化感知模型已生成: {modified_model}")

    print("\n" + "=" * 60)
    print("第三步: 执行校准")
    print("=" * 60)

    # 加载校准数据（支持 .bin 和图片）
    data_files, data_type = load_calibration_data(calib_data_path, iterations, verbose)

    # 创建推理会话（关键：注册自定义算子）
    if verbose:
        print("[INFO] 创建推理会话...")
    sess = create_amct_session(modified_model, verbose)

    # 获取输入输出信息
    input_name = sess.get_inputs()[0].name
    input_shape = sess.get_inputs()[0].shape
    if verbose:
        print(f"[INFO] 模型输入名称: {input_name}")
        print(f"[INFO] 模型输入形状: {input_shape}")

    # 获取模型期望的 batch size
    expected_batch = input_shape[0] if isinstance(input_shape[0], int) else None

    # 执行校准推理
    print(f"[INFO] 开始校准，共 {len(data_files)} 次迭代...")
    print(f"[INFO] 数据类型: {data_type}")

    success_count = 0
    error_details = []

    for i, data_path in enumerate(tqdm(data_files, desc="校准进度")):
        try:
            # 根据数据类型加载数据
            if data_type == 'bin':
                input_data = load_bin_data(data_path, input_size, expected_batch)
            else:  # image
                input_data = preprocess_image(data_path, input_size)

            # 确保数据类型正确
            input_data = input_data.astype(np.float32)

            # 执行推理（收集量化统计信息）
            _ = sess.run(None, {input_name: input_data})
            success_count += 1

        except Exception as e:
            error_msg = str(e)
            if verbose:
                print(f"\n[WARNING] 处理数据 {data_path.name} 时出错: {error_msg}")

            # 收集错误信息用于诊断
            if len(error_details) < 3:  # 只保存前3个错误
                error_details.append({
                    'file': data_path.name,
                    'error': error_msg
                })
            continue

    print(f"\n[SUCCESS] 校准完成！成功处理 {success_count}/{len(data_files)} 个样本")

    if success_count == 0:
        print("\n" + "=" * 60)
        print("错误诊断")
        print("=" * 60)

        # 分析错误原因
        if error_details:
            first_error = error_details[0]['error']

            if 'broadcast' in first_error.lower():
                print("[诊断] 检测到广播错误，这通常是 batch size 不匹配导致的")
                print("\n可能的原因:")
                print("  1. RT-DETR 的 decoder 部分不支持 batch > 1")
                print("  2. ONNX 导出时 dynamic_axes 设置不完整")
                print("\n建议解决方案:")
                print("  1. 重新导出 ONNX 模型，设置 batch=1:")
                print("     model.export(format='onnx', batch=1, dynamic=False)")
                print("  2. 或者准备 batch=1 的校准数据")
                print("  3. 如果必须使用 batch>1，需要修改 RT-DETR decoder 代码")
            else:
                print(f"[诊断] 错误信息: {first_error[:200]}...")

        raise RuntimeError("没有成功处理任何校准样本，请检查上述诊断信息")

    print("\n" + "=" * 60)
    print("第四步: 生成最终量化模型")
    print("=" * 60)

    # 生成最终的量化模型
    amct.save_model(
        modified_onnx_file=modified_model,
        record_file=record_file,
        save_path=quantized_model
    )

    print(f"[SUCCESS] 最终量化模型已保存: {quantized_model}")

    # 打印输出文件清单
    print("\n" + "=" * 60)
    print("量化完成！输出文件列表:")
    print("=" * 60)
    for file in sorted(Path(output_dir).iterdir()):
        if file.is_file():
            size_mb = file.stat().st_size / (1024 * 1024)
            print(f"  📄 {file.name:<30} ({size_mb:.2f} MB)")

    print("\n[INFO] 量化流程全部完成！")
    print(f"[INFO] 最终模型: {quantized_model}")
    print("[INFO] 该模型可以部署到华为昇腾 NPU 上运行")

    return quantized_model


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='AMCT ONNX 模型量化工具 - 华为昇腾 NPU',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 使用命令行参数
  python amct_quantize.py \\
      --model best.onnx \\
      --data /path/to/calib_data \\
      --output ./quantized \\
      --iterations 100 \\
      --input-size 640 640

支持的校准数据格式:
  - 图片文件: .jpg, .jpeg, .png, .bmp
  - 预处理数据: .bin (numpy binary 格式)
        """
    )

    parser.add_argument(
        '--base',
        type=str,
        default=BASE_PATH,
        help=f'基础路径，所有相对路径都基于此目录 (默认: {BASE_PATH})'
    )

    parser.add_argument(
        '--model',
        type=str,
        default=MODEL_PATH,
        help=f'输入的 ONNX 模型路径 (默认: {MODEL_PATH})'
    )

    parser.add_argument(
        '--data',
        type=str,
        default=CALIB_DATA_PATH,
        help=f'校准数据集目录路径 (默认: {CALIB_DATA_PATH})'
    )

    parser.add_argument(
        '--output',
        type=str,
        default=OUTPUT_DIR,
        help=f'输出目录路径 (默认: {OUTPUT_DIR})'
    )

    parser.add_argument(
        '--iterations',
        type=int,
        default=ITERATIONS,
        help=f'校准迭代次数 (默认: {ITERATIONS})'
    )

    parser.add_argument(
        '--input-size',
        type=int,
        nargs=2,
        default=list(INPUT_SIZE),
        metavar=('HEIGHT', 'WIDTH'),
        help=f'输入图片尺寸 (默认: {INPUT_SIZE[0]} {INPUT_SIZE[1]})'
    )

    parser.add_argument(
        '--skip-layers',
        type=str,
        nargs='*',
        default=SKIP_LAYERS,
        help='跳过量化的层名称列表'
    )

    parser.add_argument(
        '--no-activation-offset',
        action='store_true',
        default=not ACTIVATION_OFFSET,
        help='禁用激活偏移'
    )

    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        default=not VERBOSE,
        help='安静模式，隐藏 AMCT 详细日志'
    )

    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        default=VERBOSE,
        help='显示详细日志 (默认)'
    )

    return parser.parse_args()


def main():
    # 解析命令行参数
    args = parse_args()

    # 确定是否显示详细日志
    verbose = args.verbose and not args.quiet

    # 设置日志级别（在导入 amct 之前）
    setup_logging(verbose)

    # 解析路径
    base_path = args.base
    model_path = resolve_path(args.model, base_path)
    data_path = resolve_path(args.data, base_path)
    output_dir = resolve_path(args.output, base_path)

    # 验证输入文件
    if not os.path.exists(model_path):
        print(f"[ERROR] 模型文件不存在: {model_path}")
        sys.exit(1)

    if not os.path.exists(data_path):
        print(f"[ERROR] 校准数据目录不存在: {data_path}")
        sys.exit(1)

    # 打印配置信息
    print("\n" + "=" * 60)
    print("AMCT 模型量化配置")
    print("=" * 60)
    print(f"基础路径:       {base_path}")
    print(f"模型路径:       {model_path}")
    print(f"校准数据:       {data_path}")
    print(f"输出目录:       {output_dir}")
    print(f"迭代次数:       {args.iterations}")
    print(f"输入尺寸:       {args.input_size[0]}x{args.input_size[1]}")
    print(f"跳过的层:       {args.skip_layers if args.skip_layers else '无'}")
    print(f"激活偏移:       {'禁用' if args.no_activation_offset else '启用'}")
    print(f"详细日志:       {'开启' if verbose else '关闭'}")
    print("=" * 60)

    try:
        # 执行量化
        quantize_model(
            model_path=model_path,
            calib_data_path=data_path,
            output_dir=output_dir,
            iterations=args.iterations,
            input_size=tuple(args.input_size),
            skip_layers=args.skip_layers,
            activation_offset=not args.no_activation_offset,
            verbose=verbose
        )

    except Exception as e:
        print(f"\n[ERROR] 量化过程出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()