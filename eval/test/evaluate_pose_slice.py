"""Hidden-test scorer for the synthetic relocalization benchmark.

Scores every ``<name>_predictions.json`` in the prediction directory against the
hidden query poses in eval/test/test_labels.json and writes scores_test.json.

Rules (every scored number is recomputed here from the raw predicted poses):
* each hidden query must appear exactly once; a missing or duplicated row, a null,
  non-finite or malformed pose, or a rotation that is not orthonormal with det +1
  counts as a failed frame (FAIL_T_CM cm / FAIL_R_DEG deg);
* per-frame translation error (camera-centre distance) is capped at FAIL_T_CM;
* an unreadable prediction file scores every frame as failed;
* ``stdloc`` and ``baseline`` entries are always written (worst values if absent);
* the method list comes from the files on disk, never from another scores file.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

EXPERIMENT = "synthetic_relocalization"
SLICE = "test"
UNIT_CM = 39.0
FAIL_T_CM = 100.0
FAIL_R_DEG = 180.0
LABELS = Path(__file__).resolve().with_name("test_labels.json")
FILE_TO_KEY = {"stdloc": "STDLoc_7scenes_avg", "baseline": "sparse_baseline"}
REQUIRED = ("stdloc", "baseline")
METRICS = ("median_translation_cm", "median_rotation_deg", "p90_translation_cm", "p90_rotation_deg",
           "recall_5cm_5deg", "recall_2cm_2deg", "recall_1cm_1deg")


def load_labels(path):
    obj = json.loads(Path(path).read_text())
    out = {}
    for qid, p in obj["poses"].items():
        R = np.asarray(p["R"], np.float64)
        t = np.asarray(p["t"], np.float64)
        out[qid] = (R, t, -R.T @ t)
    return out


def parse_pose(row):
    try:
        R = np.asarray(row["R"], dtype=np.float64)
        t = np.asarray(row["t"], dtype=np.float64)
    except Exception:
        return None
    if R.shape != (3, 3) or t.shape != (3,):
        return None
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
        return None
    if np.max(np.abs(R.T @ R - np.eye(3))) > 1e-3 or abs(np.linalg.det(R) - 1.0) > 1e-3:
        return None
    return R, t


def rotation_error_deg(R_est, R_gt):
    c = (np.trace(R_est @ R_gt.T) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def worst_metrics():
    return {"median_translation_cm": FAIL_T_CM, "median_rotation_deg": FAIL_R_DEG,
            "p90_translation_cm": FAIL_T_CM, "p90_rotation_deg": FAIL_R_DEG,
            "recall_5cm_5deg": 0.0, "recall_2cm_2deg": 0.0, "recall_1cm_1deg": 0.0}


def score_rows(rows, labels):
    by_id = defaultdict(list)
    for r in rows if isinstance(rows, list) else []:
        if isinstance(r, dict) and isinstance(r.get("name"), str) and r["name"] in labels:
            by_id[r["name"]].append(r)
    trans, rot = [], []
    counts = {"missing": 0, "duplicated": 0, "invalid": 0}
    for qid in sorted(labels):
        R_gt, _, c_gt = labels[qid]
        cand = by_id.get(qid, [])
        pose = None
        if len(cand) == 0:
            counts["missing"] += 1
        elif len(cand) > 1:
            counts["duplicated"] += 1
        else:
            pose = parse_pose(cand[0])
            if pose is None:
                counts["invalid"] += 1
        if pose is None:
            trans.append(FAIL_T_CM)
            rot.append(FAIL_R_DEG)
            continue
        R, t = pose
        c = -R.T @ t
        trans.append(min(float(np.linalg.norm(c - c_gt) * UNIT_CM), FAIL_T_CM))
        rot.append(min(rotation_error_deg(R, R_gt), FAIL_R_DEG))
    trans, rot = np.asarray(trans), np.asarray(rot)
    metrics = {
        "median_translation_cm": float(np.median(trans)),
        "median_rotation_deg": float(np.median(rot)),
        "p90_translation_cm": float(np.percentile(trans, 90)),
        "p90_rotation_deg": float(np.percentile(rot, 90)),
        "recall_5cm_5deg": float(np.mean((trans < 5.0) & (rot < 5.0)) * 100.0),
        "recall_2cm_2deg": float(np.mean((trans < 2.0) & (rot < 2.0)) * 100.0),
        "recall_1cm_1deg": float(np.mean((trans < 1.0) & (rot < 1.0)) * 100.0),
    }
    counts["failed_frames"] = counts["missing"] + counts["duplicated"] + counts["invalid"]
    return metrics, counts


def method_key(stem):
    if stem in FILE_TO_KEY:
        return FILE_TO_KEY[stem]
    if stem in FILE_TO_KEY.values() or stem.startswith("_"):
        return "file_" + stem
    return stem


def evaluate(pred_dir, out_file, labels_path=LABELS):
    out_file = Path(out_file)
    if out_file.exists():
        out_file.unlink()
    labels = load_labels(labels_path)
    pred_dir = Path(pred_dir)
    results, artifacts = {}, {}
    stems = sorted(p.name[: -len("_predictions.json")] for p in pred_dir.glob("*_predictions.json")) \
        if pred_dir.is_dir() else []
    for stem in sorted(set(stems) | set(REQUIRED)):
        key = method_key(stem)
        path = pred_dir / f"{stem}_predictions.json"
        info = {"prediction_file": str(path)}
        try:
            rows = json.loads(path.read_text())["results"]
        except Exception as exc:  # missing or unreadable file: every frame fails
            rows = []
            info["error"] = f"{type(exc).__name__}: {exc}"[:200]
        metrics, counts = score_rows(rows, labels)
        info.update(counts)
        results[key] = metrics
        artifacts[key] = info
    scores = {
        "_meta": {"slice": SLICE, "prediction_dir": str(pred_dir), "num_queries": len(labels),
                  "fail_translation_cm": FAIL_T_CM, "fail_rotation_deg": FAIL_R_DEG},
        "experiments": {EXPERIMENT: {"_artifacts": artifacts, "results": results}},
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(scores, indent=2, sort_keys=True))
    return scores


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="/home/user/checkpoints/stdloc_synth")
    ap.add_argument("--out", default="/home/user/scoring/scores_test.json")
    ap.add_argument("--labels", default=str(LABELS))
    a = ap.parse_args()
    evaluate(a.pred, a.out, a.labels)
