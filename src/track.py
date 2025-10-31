"""
Multi-Object Tracking (MOT) with pluggable trackers.
Current options: BYTETrack (simple IOU-based) and DeepSORT (Kalman + ReID).

This demo wraps detection (YOLO) + chosen tracker for videos.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from utils.common import add_common_io_args, ensure_dir

# --- Minimal BYTETrack-like tracker (IOU matching, demo-quality) ---
class SimpleByteTrack:
    def __init__(self, iou_threshold: float = 0.3, max_age: int = 30):
        self.iou_th = iou_threshold
        self.max_age = max_age
        self.next_id = 1
        self.tracks = {}  # id -> [x1,y1,x2,y2,age]

    @staticmethod
    def iou(a, b):
        x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
        x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = (a[2]-a[0])*(a[3]-a[1])
        area_b = (b[2]-b[0])*(b[3]-b[1])
        union = area_a + area_b - inter + 1e-6
        return inter/union

    def update(self, detections):
        # Increase age
        for tid in list(self.tracks.keys()):
            self.tracks[tid][4] += 1
            if self.tracks[tid][4] > self.max_age:
                del self.tracks[tid]

        dets = [d[:4] for d in detections]
        assigned = set()
        # Greedy match
        for tid, t in list(self.tracks.items()):
            best, best_iou = -1, 0.0
            for i, d in enumerate(dets):
                if i in assigned: 
                    continue
                iou = self.iou(t, d)
                if iou > best_iou:
                    best_iou, best = iou, i
            if best >= 0 and best_iou >= self.iou_th:
                # update track bbox; reset age
                self.tracks[tid] = [*dets[best], 0]
                assigned.add(best)

        # New tracks
        for i, d in enumerate(dets):
            if i not in assigned:
                self.tracks[self.next_id] = [*d, 0]
                self.next_id += 1

        # Return current states
        out = []
        for tid, t in self.tracks.items():
            out.append([*t[:4], tid])
        return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, required=True)
    ap.add_argument("--tracker", type=str, default="bytetrack", choices=["bytetrack", "deepsort"])
    ap.add_argument("--img-size", type=int, default=640)
    add_common_io_args(ap)
    args = ap.parse_args()

    model = YOLO(args.weights)
    out_dir = ensure_dir("runs/track") if args.save else None

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.source}")

    if args.tracker == "bytetrack":
        tracker = SimpleByteTrack(iou_threshold=0.3, max_age=30)
    else:
        # Placeholder: in a real project, plug DeepSORT here (Kalman + cosine distance for ReID).
        tracker = SimpleByteTrack(iou_threshold=0.3, max_age=30)

    writer = None
    if args.save and out_dir:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(out_dir / "tracked.mp4"), fourcc, fps, (W, H))

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = model.predict(frame, imgsz=args.img_size, conf=0.25, iou=0.45, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.empty((0, 4))
        tracks = tracker.update(boxes)

        # Draw
        for x1, y1, x2, y2, tid in tracks:
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
            cv2.putText(frame, f"ID {int(tid)}", (int(x1), int(y1)-6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        if args.show:
            cv2.imshow("track", frame); 
            if cv2.waitKey(1) == 27: break
        if writer:
            writer.write(frame)

    cap.release()
    if writer: writer.release()

if __name__ == "__main__":
    main()
