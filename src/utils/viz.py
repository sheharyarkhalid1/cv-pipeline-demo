"""
Visualization helpers using OpenCV.
"""
from __future__ import annotations
import cv2
import numpy as np

def draw_boxes(frame: np.ndarray, boxes, labels=None, color=(0, 255, 0)) -> np.ndarray:
    out = frame.copy()
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = map(int, b[:4])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        if labels is not None:
            cv2.putText(out, str(labels[i]), (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out

def overlay_mask(frame: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """mask: (H,W) boolean or 0/1"""
    out = frame.copy()
    m = (mask > 0).astype(np.uint8) * 255
    color = np.zeros_like(out)
    color[..., 1] = 255  # green overlay
    out = cv2.addWeighted(out, 1.0, color, alpha, 0, out, mask=m)
    return out
