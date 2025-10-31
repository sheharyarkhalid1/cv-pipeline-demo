"""
Latency profiler for image inference.
"""
from __future__ import annotations
import argparse, time
from pathlib import Path
import cv2
from ultralytics import YOLO
from utils.common import ensure_dir

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, required=True)
    ap.add_argument("--source", type=str, required=True)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--img-size", type=int, default=640)
    ap.add_argument("--output", type=str, default="runs/latency.txt")
    args = ap.parse_args()

    model = YOLO(args.weights)
    imgs = []
    for p in Path(args.source).glob("*.*"):
        img = cv2.imread(str(p))
        if img is None: 
            continue
        imgs.append(img)
    if not imgs:
        raise RuntimeError("No images found for latency test.")

    # Warm-up
    for _ in range(args.warmup):
        _ = model.predict(imgs[0], imgsz=args.img_size, verbose=False)

    # Timed
    t0 = time.perf_counter()
    for i in range(args.iters):
        _ = model.predict(imgs[i % len(imgs)], imgsz=args.img_size, verbose=False)
    dt = time.perf_counter() - t0
    ms_per_inf = (dt / args.iters) * 1000.0

    out = ensure_dir("runs") / Path(args.output).name
    out.write_text(f"Latency (ms/inference): {ms_per_inf:.2f}\n", encoding="utf-8")
    print(f"Latency (ms/inference): {ms_per_inf:.2f}\nSaved: {out}")

if __name__ == "__main__":
    main()
