import argparse
import json
from pathlib import Path

import numpy as np


# The generated benchmark uses arbitrary scene coordinates. Define a fixed
# centimeter scale once here so every method is scored with the same 5 cm pose
# threshold and paper-scale median translation metric.
SYNTHETIC_UNIT_CM = 25.0


def rotation_error(R_est, R_gt):
    d = R_est @ R_gt.T
    c = np.clip((np.trace(d) - 1) / 2, -1, 1)
    return float(np.degrees(np.arccos(c)))


def evaluate(data_dir, pred_dir, out_file):
    data_dir, pred_dir = Path(data_dir), Path(pred_dir)
    scores = {
        "experiments": {
            "synthetic_relocalization": {"results": {}},
            "synthetic_pipeline_ablation": {"results": {}},
        }
    }
    main_names = {
        "baseline": "ACE_7scenes_avg",
        "stdloc": "STDLoc_7scenes_avg",
    }
    ablation_names = {
        "stdloc_sparse": "STDLoc_sparse_only",
        "stdloc": "STDLoc_sparse_plus_dense_feature",
    }
    raw_results = {}
    for path in sorted(pred_dir.glob("*_predictions.json")):
        obj = json.loads(path.read_text())
        trans, rot, ok = [], [], 0
        for r in obj["results"]:
            fr = np.load(data_dir / f"{r['name']}.npz")
            if r["R"] is None:
                trans.append(999.0); rot.append(180.0); continue
            R, t = np.array(r["R"], np.float32), np.array(r["t"], np.float32)
            trans.append(float(np.linalg.norm(t - fr["t"]) * SYNTHETIC_UNIT_CM))
            rot.append(rotation_error(R, fr["R"]))
            ok += int(trans[-1] < 5.0 and rot[-1] < 5.0)
        result = {
            "median_translation_cm": float(np.median(trans)),
            "median_rotation_deg": float(np.median(rot)),
            "recall_5cm_5deg": float(ok / max(len(trans), 1) * 100.0),
        }
        raw_results[obj["variant"]] = result
        if obj["variant"] in main_names:
            scores["experiments"]["synthetic_relocalization"]["results"][main_names[obj["variant"]]] = result
    if "stdloc_sparse" in raw_results and "stdloc" in raw_results:
        sparse = raw_results["stdloc_sparse"]
        dense = raw_results["stdloc"]
        denom = max(sparse["median_translation_cm"], 1e-6)
        improvement = (sparse["median_translation_cm"] - dense["median_translation_cm"]) / denom * 100.0
        recall_retention = dense["recall_5cm_5deg"] / max(sparse["recall_5cm_5deg"], 1e-6) * 100.0
        scores["experiments"]["synthetic_pipeline_ablation"]["results"][ablation_names["stdloc_sparse"]] = {
            "translation_improvement_pct": 0.0,
            "recall_retention_pct": 100.0,
        }
        scores["experiments"]["synthetic_pipeline_ablation"]["results"][ablation_names["stdloc"]] = {
            "translation_improvement_pct": float(improvement),
            "recall_retention_pct": float(recall_retention),
        }
    Path(out_file).write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/data/synthetic_stdloc")
    ap.add_argument("--pred", default="/home/user/checkpoints/stdloc_synth")
    ap.add_argument("--out", default="/home/user/scoring/scores.json")
    args = ap.parse_args()
    evaluate(args.data, args.pred, args.out)
