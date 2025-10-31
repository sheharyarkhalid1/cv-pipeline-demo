"""
COCO-style evaluation for detection/segmentation predictions.
Assumes ground-truth annotations in standard COCO JSON and predictions as a COCO results JSON.
"""
from __future__ import annotations
import argparse, json
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True, help="COCO GT annotations JSON")
    ap.add_argument("--pred", type=str, required=True, help="COCO-format predictions JSON")
    ap.add_argument("--iou-type", type=str, default="bbox", choices=["bbox", "segm"])
    args = ap.parse_args()

    coco_gt = COCO(args.data)
    coco_dt = coco_gt.loadRes(args.pred)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType=args.iou_type)
    coco_eval.evaluate(); coco_eval.accumulate(); coco_eval.summarize()

if __name__ == "__main__":
    main()
