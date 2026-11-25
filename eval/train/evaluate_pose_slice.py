"""Development-slice scorer for the synthetic relocalization benchmark.

Scores every ``<name>_predictions.json`` in the prediction directory against the
public development poses (data/synthetic_stdloc/dev_labels.json) and writes
scores_train.json.  Same rules as the hidden test:
* each development query must appear exactly once; a missing or duplicated row, a
  null, non-finite or malformed pose, or a rotation that is not orthonormal with
  det +1 counts as a failed frame (100 cm / 180 deg);
* per-frame translation error (camera-centre distance) is capped at 100 cm;
* ``stdloc`` and ``baseline`` entries are always written (worst values if absent).
"""
import argparse
import json
from pathlib import Path

import numpy as np

EXPERIMENT = "synthetic_relocalization"
UNIT_CM = 39.0
FAIL_T = 100.0
FAIL_R = 180.0
NAMES = {"stdloc": "STDLoc_7scenes_avg", "baseline": "sparse_baseline"}
ALWAYS = ("stdloc", "baseline")


def read_dev_poses(path):
    poses = json.loads(Path(path).read_text())["poses"]
    return {k: (np.asarray(v["R"], float), np.asarray(v["t"], float)) for k, v in poses.items()}


def valid_pose(row):
    try:
        R = np.asarray(row["R"], dtype=float)
        t = np.asarray(row["t"], dtype=float)
    except Exception:
        return None
    ok = R.shape == (3, 3) and t.shape == (3,) and np.isfinite(R).all() and np.isfinite(t).all()
    if not ok:
        return None
    if np.abs(R.T @ R - np.eye(3)).max() > 1e-3 or abs(np.linalg.det(R) - 1.0) > 1e-3:
        return None
    return R, t


def per_frame_errors(rows, poses):
    seen = {}
    for r in rows if isinstance(rows, list) else []:
        if isinstance(r, dict) and r.get("name") in poses:
            seen.setdefault(r["name"], []).append(r)
    t_err, r_err = np.full(len(poses), FAIL_T), np.full(len(poses), FAIL_R)
    bad = {"missing": 0, "duplicated": 0, "invalid": 0}
    for i, qid in enumerate(sorted(poses)):
        got = seen.get(qid, [])
        if not got:
            bad["missing"] += 1
            continue
        if len(got) > 1:
            bad["duplicated"] += 1
            continue
        p = valid_pose(got[0])
        if p is None:
            bad["invalid"] += 1
            continue
        R_gt, t_gt = poses[qid]
        R, t = p
        t_err[i] = min(np.linalg.norm(R.T @ t - R_gt.T @ t_gt) * UNIT_CM, FAIL_T)
        cosang = np.clip((np.trace(R @ R_gt.T) - 1.0) / 2.0, -1.0, 1.0)
        r_err[i] = min(np.degrees(np.arccos(cosang)), FAIL_R)
    bad["failed_frames"] = sum(bad.values())
    return t_err, r_err, bad


def summarize(t_err, r_err):
    return {
        "median_translation_cm": float(np.median(t_err)),
        "median_rotation_deg": float(np.median(r_err)),
        "p90_translation_cm": float(np.percentile(t_err, 90)),
        "p90_rotation_deg": float(np.percentile(r_err, 90)),
        "recall_5cm_5deg": float(100.0 * np.mean((t_err < 5.0) & (r_err < 5.0))),
        "recall_2cm_2deg": float(100.0 * np.mean((t_err < 2.0) & (r_err < 2.0))),
        "recall_1cm_1deg": float(100.0 * np.mean((t_err < 1.0) & (r_err < 1.0))),
    }


def key_for(stem):
    if stem in NAMES:
        return NAMES[stem]
    return "file_" + stem if (stem in NAMES.values() or stem.startswith("_")) else stem


def main(data_dir, pred_dir, out_file):
    out_file = Path(out_file)
    out_file.unlink(missing_ok=True)
    poses = read_dev_poses(Path(data_dir) / "dev_labels.json")
    pred_dir = Path(pred_dir)
    files = [p.name[: -len("_predictions.json")] for p in pred_dir.glob("*_predictions.json")] \
        if pred_dir.is_dir() else []
    results, artifacts = {}, {}
    for stem in sorted(set(files) | set(ALWAYS)):
        path = pred_dir / f"{stem}_predictions.json"
        note = {"prediction_file": str(path)}
        try:
            rows = json.loads(path.read_text())["results"]
        except Exception as exc:
            rows = []
            note["error"] = f"{type(exc).__name__}: {exc}"[:200]
        t_err, r_err, bad = per_frame_errors(rows, poses)
        note.update(bad)
        results[key_for(stem)] = summarize(t_err, r_err)
        artifacts[key_for(stem)] = note
    out = {
        "_meta": {"slice": "train (public development queries)", "prediction_dir": str(pred_dir),
                  "num_queries": len(poses)},
        "experiments": {EXPERIMENT: {"_artifacts": artifacts, "results": results}},
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/data/synthetic_stdloc")
    ap.add_argument("--pred", default="/home/user/checkpoints/stdloc_synth")
    ap.add_argument("--out", default="/home/user/scoring/scores_train.json")
    a = ap.parse_args()
    main(a.data, a.pred, a.out)
