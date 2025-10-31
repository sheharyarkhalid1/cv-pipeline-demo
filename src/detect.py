"""
Object detection pipeline using Ultralytics YOLO.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import cv2
from ultralytics import YOLO
from utils.common import add_common_io_args, ensure_dir
from utils.viz import draw_boxes

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, required=True, help="YOLO weights .pt")
    ap.add_argument("--img-size", type=int, default=640)
    add_common_io_args(ap)
    args = ap.parse_args()

    model = YOLO(args.weights)

    source = Path(args.source)
    out_dir = ensure_dir("runs/detect") if args.save else None

    paths = list(source.glob("*.*")) if source.is_dir() else [source]
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        res = model.predict(img, imgsz=args.img_size, conf=0.25, iou=0.45, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else []
        cls_ids = res.boxes.cls.cpu().numpy().astype(int) if res.boxes is not None else []
        out = draw_boxes(img, boxes, cls_ids)

        if args.save and out_dir:
            save_path = out_dir / p.name
            cv2.imwrite(str(save_path), out)
        if args.show:
            cv2.imshow("detect", out); cv2.waitKey(1)

if __name__ == "__main__":
    main()
