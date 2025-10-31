"""
Tracking evaluation wrapper using TrackEval (https://github.com/JonathonLuiten/TrackEval).
Expects MOT-format GT and predictions (one text per sequence).
"""
from __future__ import annotations
import argparse, os
from trackeval import eval as trackeval

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=str, required=True, help="Path to MOT-format GT root")
    ap.add_argument("--pred", type=str, required=True, help="Path to MOT-format predictions root")
    ap.add_argument("--metrics", nargs="+", default=["HOTA", "CLEAR", "Identity"], help="Which metrics")
    args = ap.parse_args()

    # TrackEval config
    dataset_config = {
        "GT_FOLDER": args.gt,
        "TRACKERS_FOLDER": args.pred,
        "SEQMAP_FILE": None,   # auto-discover
        "SEQMAP_FOLDER": None,
        "TRACKERS_TO_EVAL": ["tracker"],  # name of your predictions folder
        "DO_PREPROC": True,
    }
    eval_config = {"USE_PARALLEL": False, "NUM_CORES": 1}
    metrics_config = {"METRICS": args.metrics}

    evaluator = trackeval.Evaluator(eval_config)
    dataset_list = [trackeval.datasets.MotChallenge2DBox(dataset_config)]
    metrics_list = [getattr(trackeval.metrics, m)() for m in metrics_config["METRICS"]]
    output_res, _ = evaluator.evaluate(dataset_list, metrics_list)

    # Print IDF1 if available
    try:
        idf1 = output_res["MotChallenge2DBox"]["tracker"]["COMBINED_SEQ"]["OVERALL"]["IDF1"]
        print(f"IDF1: {idf1:.2f}")
    except Exception:
        pass

if __name__ == "__main__":
    main()
