# prepare_calib_data.py
# 准备量化校准用数据集
import os
import cv2
import numpy as np
from pathlib import Path
import random

# 配置
DATA_DIR = '../datasets/Arrowhead2025/images'      # 校准图像来源（示例路径）
OUTPUT_DIR = '../datasets/Arrowhead2025/calib_data' # 保存路径（示例路径）
NUM_SAMPLES = 100  # 采样张数
IMG_SIZE = 640


def letterbox(im, new_shape=(640, 640), color=(114, 114, 114)):
    """与推理时一致的预处理"""
    shape = im.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 获取图像列表
    img_paths = list(Path(DATA_DIR).glob('*.jpg')) + list(Path(DATA_DIR).glob('*.png'))
    print(f"找到 {len(img_paths)} 张图像")

    # 随机采样
    if len(img_paths) > NUM_SAMPLES:
        img_paths = random.sample(img_paths, NUM_SAMPLES)

    for i, p in enumerate(img_paths):
        # 读取并预处理
        im = cv2.imread(str(p))
        im = letterbox(im, (IMG_SIZE, IMG_SIZE))

        # BGR -> RGB, HWC -> CHW, 归一化
        im = im[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        im = np.ascontiguousarray(im)

        # 保存为bin
        out_path = os.path.join(OUTPUT_DIR, f'{p.stem}.bin')
        im.tofile(out_path)

        if (i + 1) % 50 == 0:
            print(f"已处理 {i + 1}/{len(img_paths)}")

    print(f"\n✅ 校准数据已保存至 {OUTPUT_DIR}")
    print(f"   共 {len(img_paths)} 个文件")


if __name__ == '__main__':
    main()