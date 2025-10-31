# CV Pipelines Demo (Detection • Tracking • Segmentation)

A clean, production-style reference repo to showcase how I write code and structure computer-vision projects.
It includes **object detection**, **instance segmentation**, **multi-object tracking**, and **evaluation** with
**precision/recall**, **mAP (COCO)**, **IDF1**, and **latency** profiling.

> Built to be readable first. You can run the end-to-end examples with a few commands.

---

## Highlights

- **Detection & Segmentation**: Ultralytics YOLO (v8/v9) interface for quick baselines.
- **Tracking**: BYTETrack/DeepSORT options via a lightweight tracker abstraction.
- **Evaluation**:
  - Detection/segmentation: COCO-style metrics (**precision/recall, AP, mAP@.5:.95**)
  - Tracking: **IDF1**, MOTA/MOTP via `trackeval`
- **Latency**: Warm-up + timed runs, image & video pipelines.
- **Config-first**: YAML configs for reproducibility.
- **Type hints & docstrings** throughout.

> **Note**: This is a public demo. No NDA or confidential materials are included.

---

## Quickstart

### 1) Setup (Python 3.10+ recommended)

```bash
python -m venv .venv && source .venv/bin/activate   # (on Windows: .venv\Scripts\activate)
pip install -r requirements.txt
```

### 2) Sanity Run (single image)

```bash
# Detection
python src/detect.py --weights yolov8n.pt --source samples/images --save

# Segmentation
python src/segment.py --weights yolov8n-seg.pt --source samples/images --save

# Tracking (runs detection + tracking)
python src/track.py --weights yolov8n.pt --source samples/videos/demo.mp4 --tracker bytetrack --save
```

### 3) Evaluate

```bash
# Detection/Segmentation on COCO-format data
python src/eval_detection.py --data data/coco_example/annotations.json --pred runs/detect/preds.json

# Tracking (MOT-format)
python src/eval_tracking.py --gt data/mot_example --pred runs/track/mot_preds --metrics IDF1 MOTA
```

### 4) Measure Latency

```bash
python src/utils/latency.py --weights yolov8n.pt --source samples/images --warmup 5 --iters 50
```

---

## Repo Layout

```
cv-pipelines-demo/
├─ configs/
│  ├─ default.yaml
├─ data/                 # place your datasets here (coco/mot format examples)
├─ samples/
│  ├─ images/            # demo images
│  └─ videos/            # demo videos
├─ runs/                 # outputs (auto-created)
├─ src/
│  ├─ detect.py
│  ├─ segment.py
│  ├─ track.py
│  ├─ eval_detection.py
│  ├─ eval_tracking.py
│  └─ utils/
│     ├─ common.py
│     ├─ viz.py
│     └─ latency.py
├─ requirements.txt
├─ Dockerfile
├─ pyproject.toml
├─ .gitignore
└─ LICENSE
```

---

## Notes

- **Models**: You can swap in your own weights. Defaults point to small YOLO models for speed.
- **Trackers**: Supports `bytetrack` and `deepsort` via abstraction. You can add your own easily.
- **Eval**: Bring your own COCO/MOT-format datasets; the scripts will validate schema and guide you.
- **Reproducibility**: Use `configs/default.yaml` and commit experiment configs alongside results.

If you want a deeper dive, check the inline docstrings in each `src/*.py` file.
