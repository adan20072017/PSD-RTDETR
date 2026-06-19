# cam_rtdetr_om.py
# -------------------------------------------------------------
# USB 摄像头 → RT-DETR .om → 画框 → 回显 & 保存 mp4
# 2025-12-22  by Adan-Lab
# -------------------------------------------------------------
import cv2, datetime, os, time, numpy as np, torch
from mindx.sdk import Tensor, base
from det_utils import letterbox, scale_coords, draw_bbox

# ============ 配置 ============
DEVICE_ID   = 0
MODEL_PATH  = 'weights/best_int8.om'           # ★ RT-DETR INT8 .om（示例路径）
LABEL_PATH  = 'datasets/Arrowhead2025.txt'     # ★ 类别文件
IMG_SIZE    = 640
CONF_THR    = 0.25
USE_NMS     = False                           # RT-DETR 通常不用
IOU_THR     = 0.5                             # 若真要 NMS 时用
# ==============================

# ---------- 初始化 ----------
print('[INFO] 初始化 Ascend …')
base.mx_init()
model = base.model(MODEL_PATH, DEVICE_ID)

names = {i: n.strip() for i, n in enumerate(open(LABEL_PATH))}
print(f'[INFO] 类别数: {len(names)}')

# ---------- 简易 NMS（可选） ----------
def simple_nms(xyxy, scores, iou_thr=0.5):
    '''torchvision.ops.nms 的轻量封装'''
    keep = torch.ops.torchvision.nms(
        torch.tensor(xyxy), torch.tensor(scores), iou_thr)
    return keep.numpy()

# ---------- 单帧推理 ----------
def infer_one(bgr):
    """输入 BGR uint8，输出 画好框的 BGR"""
    im0 = bgr.copy()
    im, ratio, pad = letterbox(im0, (IMG_SIZE, IMG_SIZE))
    im = im[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    im = Tensor(np.ascontiguousarray(im[None]))

    # 推理
    out = model.infer([im])[0]; out.to_host()
    out = np.array(out)                         # (1,300,4+nc)
    boxes, cls_p = out[0, :, :4], out[0, :, 4:]
    conf = cls_p.max(-1); cls_id = cls_p.argmax(-1)
    keep = conf > CONF_THR
    boxes, conf, cls_id = boxes[keep], conf[keep], cls_id[keep]

    if not boxes.size:
        return im0                              # 无检测

    # cxcywh → xyxy @640
    xyxy = np.empty_like(boxes)
    xyxy[:, 0] = (boxes[:, 0] - boxes[:, 2]/2) * IMG_SIZE
    xyxy[:, 1] = (boxes[:, 1] - boxes[:, 3]/2) * IMG_SIZE
    xyxy[:, 2] = (boxes[:, 0] + boxes[:, 2]/2) * IMG_SIZE
    xyxy[:, 3] = (boxes[:, 1] + boxes[:, 3]/2) * IMG_SIZE

    # （可选）NMS
    if USE_NMS:
        keep_idx = simple_nms(xyxy, conf, IOU_THR)
        xyxy, conf, cls_id = xyxy[keep_idx], conf[keep_idx], cls_id[keep_idx]

    # 映射回原分辨率
    det = np.column_stack([xyxy, conf, cls_id.astype(np.float32)])
    scale_coords((IMG_SIZE, IMG_SIZE), det[:, :4], im0.shape,
                 ratio_pad=(ratio, pad))

    # 画框
    img_vis = draw_bbox(det, im0, (0, 255, 0), 2, names)
    return img_vis

# ========== 摄像头 ==========
cap = cv2.VideoCapture(0)
assert cap.isOpened(), '❌ 未检测到摄像头'
fps_cam   = cap.get(cv2.CAP_PROP_FPS) or 30
w, h      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc    = cv2.VideoWriter_fourcc(*'mp4v')
out_dir   = 'runs/video'
os.makedirs(out_dir, exist_ok=True)
out_name  = os.path.join(out_dir, f'video_result_{datetime.datetime.now():%m%d%H%M%S}.mp4')
writer    = cv2.VideoWriter(out_name, fourcc, fps_cam, (w, h))
print(f'[INFO] 摄像头分辨率: {w}×{h}, fps:{fps_cam:.1f}')
print(f'[INFO] 输出视频: {out_name}')
print('[INFO] 按 Ctrl+C 退出 …')

t_last, frame_cnt = time.time(), 0
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print('[WARN] 读帧失败'); break

        t0 = time.time()
        vis = infer_one(frame)
        t1 = time.time()

        frame_cnt += 1
        fps = 1.0 / (t1 - t_last)
        t_last = t1

        # 在左上角写 FPS
        cv2.putText(vis, f'FPS: {fps:.2f}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        writer.write(vis)
        # 如果有显示器，可解开下面两行（无显示器的开发板用上面的 Ctrl+C 退出）
        # cv2.imshow('RT-DETR', vis)
        # if cv2.waitKey(1) & 0xFF == 27: break   # ESC 退出

except KeyboardInterrupt:
    print('\n[INFO] 手动终止')
finally:
    cap.release(); writer.release()
    cv2.destroyAllWindows()
    sec = frame_cnt / fps_cam
    print(f'[INFO] 处理 {frame_cnt} 帧 ≈ {sec:.1f}s, 已保存到 {out_name}')
