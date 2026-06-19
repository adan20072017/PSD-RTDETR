# detect.py
# -*- coding: utf-8 -*-

import os
import cv2
import numpy as np
import torch
import random
from mindx.sdk import Tensor, base

# =========================
# ========= 定 义 =========
# =========================

DEVICE_ID   = 0
MODEL_PATH  = 'weights/best_int8.om'                # INT8 .om（示例路径；仓库已在 weights/ 下提供 best_int8.om）
INPUT_PATH  = '../datasets/Arrowhead2025/images'    # 单张图片 or 文件夹（示例路径）
OUTPUT_DIR  = 'runs/detect/Arrowhead2025'
LABEL_PATH  = 'datasets/Arrowhead2025.txt'

IMG_SIZE    = 640
CONF_THRES  = 0.25
IOU_THRES   = 0.5
USE_NMS     = False

IMG_FORMATS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')

from det_utils import letterbox, scale_coords, get_labels_from_txt, nms


# =========================
# ======== 可视化模块 ======
# =========================

def generate_colors(num_classes):   # 颜色控制
    colors = []
    for i in range(num_classes):
        hue = int(179 * i / num_classes)
        color = np.uint8([[[hue, 255, 255]]])
        color = cv2.cvtColor(color, cv2.COLOR_HSV2BGR)[0][0]
        colors.append((int(color[0]), int(color[1]), int(color[2])))
    return colors


def draw_bbox(pred, img, names):
    h, w = img.shape[:2]

    line_thickness = max(2, int(min(h, w) * 0.0015)) # 框线粗细
    font_scale = max(0.3, min(h, w) / 1500)  # 字体大小控制
    font_thickness = max(1, int(line_thickness * 0.7))  # 字体粗细控制

    colors = generate_colors(len(names))

    for det in pred:
        x1, y1, x2, y2, conf, cls_id = det
        cls_id = int(cls_id)
        color = colors[cls_id]

        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

        # 画框
        cv2.rectangle(img, (x1, y1), (x2, y2),
                      color, line_thickness, cv2.LINE_AA)

        label = f"{names[cls_id]} {conf:.2f}"

        (tw, th), _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            font_thickness
        )

        # 半透明标签背景
        overlay = img.copy()
        cv2.rectangle(
            overlay,
            (x1, y1 - th - 6),
            (x1 + tw, y1),
            color,
            -1
        )
        img = cv2.addWeighted(overlay, 0.5, img, 0.5, 0)    # 标签背景

        cv2.putText(
            img,
            label,
            (x1, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255,255,255),
            font_thickness,
            cv2.LINE_AA
        )

    return img


# =========================
# ======== 推理单图 ========
# =========================

def infer_one_image(model, img_path, names):

    orig = cv2.imread(img_path)
    if orig is None:
        print(f"❌ 无法读取: {img_path}")
        return

    img, ratio, pad = letterbox(orig, new_shape=[IMG_SIZE, IMG_SIZE])
    img = img[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    img = Tensor(np.ascontiguousarray(img[None]))

    # 推理
    out = model.infer([img])[0]
    out.to_host()
    out = np.array(out)

    boxes     = out[0, :, :4]
    cls_probs = out[0, :, 4:]

    conf = cls_probs.max(-1)
    cls  = cls_probs.argmax(-1)

    keep = conf > CONF_THRES
    boxes, conf, cls = boxes[keep], conf[keep], cls[keep]

    if boxes.shape[0] == 0:
        print(f"⚠️ 无检测结果: {os.path.basename(img_path)}")
        return

    # 0-1 → 640
    xyxy = np.empty_like(boxes)
    xyxy[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2) * IMG_SIZE
    xyxy[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2) * IMG_SIZE
    xyxy[:, 2] = (boxes[:, 0] + boxes[:, 2] / 2) * IMG_SIZE
    xyxy[:, 3] = (boxes[:, 1] + boxes[:, 3] / 2) * IMG_SIZE

    pred = np.column_stack([xyxy, conf, cls.astype(np.float32)])

    # 可选 NMS
    if USE_NMS:
        pred = nms(torch.tensor(pred[None]), CONF_THRES, IOU_THRES)[0].numpy()

    # 映射回原图
    scale_coords([IMG_SIZE, IMG_SIZE], pred[:, :4],
                 orig.shape, ratio_pad=(ratio, pad))

    # 可视化
    vis = draw_bbox(pred, orig.copy(), names)

    # 保存（保留原文件名）
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_path = os.path.join(OUTPUT_DIR, os.path.basename(img_path))
    cv2.imwrite(save_path, vis)

    print(f"✅ 完成: {save_path}")


# =========================
# ========= 主函数 =========
# =========================

def main():

    base.mx_init()
    names = get_labels_from_txt(LABEL_PATH)
    model = base.model(MODEL_PATH, DEVICE_ID)

    if os.path.isfile(INPUT_PATH):
        infer_one_image(model, INPUT_PATH, names)

    elif os.path.isdir(INPUT_PATH):

        files = sorted(os.listdir(INPUT_PATH))
        images = [f for f in files if f.lower().endswith(IMG_FORMATS)]

        print(f"📂 发现 {len(images)} 张图片")

        for img_name in images:
            img_path = os.path.join(INPUT_PATH, img_name)
            infer_one_image(model, img_path, names)

    else:
        print("❌ INPUT_PATH 不存在")


if __name__ == "__main__":
    main()