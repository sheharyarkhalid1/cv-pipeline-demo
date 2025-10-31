"""
Instance segmentation pipeline using Ultralytics YOLO-seg.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from utils.common import add_common_io_args, ensure_dir
from utils.viz import overlay_mask

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, required=True, help="YOLO-seg weights .pt")
    ap.add_argument("--img-size", type=int, default=640)
    add_common_io_args(ap)
    args = ap.parse_args()

    model = YOLO(args.weights)
    source = Path(args.source)
    out_dir = ensure_dir("runs/segment") if args.save else None

    paths = list(source.glob("*.*")) if source.is_dir() else [source]
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        res = model.predict(img, imgsz=args.img_size, conf=0.25, iou=0.45, verbose=False)[0]
        out = img.copy()
        if res.masks is not None:
            masks = res.masks.data.cpu().numpy()  # (N, H, W)
            for m in masks:
                out = overlay_mask(out, (m > 0.5).astype(np.uint8))
        if args.save and out_dir:
            (out_dir / "vis").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_dir / "vis" / p.name), out)
        if args.show:
            cv2.imshow("segment", out); cv2.waitKey(1)

if __name__ == "__main__":
    main()
