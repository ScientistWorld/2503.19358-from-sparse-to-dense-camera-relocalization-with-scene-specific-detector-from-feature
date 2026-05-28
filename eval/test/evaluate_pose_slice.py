import argparse
import json
from pathlib import Path

import numpy as np


SYNTHETIC_UNIT_CM = 39.0
EXPERIMENT = "synthetic_relocalization"
SLICE = "test"
VARIANT_TO_METHOD = {
    "baseline": "ACE_7scenes_avg",
    "stdloc": "STDLoc_7scenes_avg",
}
BLOCK_SIZE = 5
TEST_BLOCKS = {0, 2, 6, 7}


def rotation_error(R_est, R_gt):
    d = R_est @ R_gt.T
    c = np.clip((np.trace(d) - 1) / 2, -1, 1)
    return float(np.degrees(np.arccos(c)))


def load_slice_names(data_dir):
    manifest = json.loads((Path(data_dir) / "manifest.json").read_text())
    eval_names = [f["name"] for f in manifest["frames"] if f["split"] == "test"]
    return {name for idx, name in enumerate(eval_names) if (idx // BLOCK_SIZE) in TEST_BLOCKS}


def load_required_methods(train_scores):
    path = Path(train_scores)
    if not path.is_file():
        return None
    obj = json.loads(path.read_text())
    exp = obj.get("experiments", {}).get(EXPERIMENT, {})
    results = exp.get("results", exp)
    return {name for name in results if not name.startswith("_")}


def method_name_for_prediction(path, obj, include_unregistered=True):
    variant = obj.get("variant") or path.name.removesuffix("_predictions.json")
    if variant in VARIANT_TO_METHOD:
        return VARIANT_TO_METHOD[variant]
    if include_unregistered:
        return obj.get("method_name") or variant
    return None


def metric_block(rows, data_dir):
    trans, rot, ok_5, ok_2 = [], [], 0, 0
    missing_pose = 0
    for r in rows:
        fr = np.load(data_dir / f"{r['name']}.npz")
        if r.get("R") is None or r.get("t") is None:
            trans.append(999.0)
            rot.append(180.0)
            missing_pose += 1
            continue
        R = np.array(r["R"], np.float32)
        t = np.array(r["t"], np.float32)
        terr = float(np.linalg.norm(t - fr["t"]) * SYNTHETIC_UNIT_CM)
        rerr = rotation_error(R, fr["R"])
        trans.append(terr)
        rot.append(rerr)
        ok_5 += int(terr < 5.0 and rerr < 5.0)
        ok_2 += int(terr < 2.0 and rerr < 2.0)

    n = max(len(rows), 1)
    return {
        "median_translation_cm": float(np.median(trans)) if trans else 999.0,
        "median_rotation_deg": float(np.median(rot)) if rot else 180.0,
        "recall_5cm_5deg": float(ok_5 / n * 100.0),
        "p90_translation_cm": float(np.percentile(trans, 90)) if trans else 999.0,
        "p90_rotation_deg": float(np.percentile(rot, 90)) if rot else 180.0,
        "recall_2cm_2deg": float(ok_2 / n * 100.0),
        "valid_pose_fraction": float((n - missing_pose) / n),
    }, missing_pose


def evaluate(data_dir, pred_dir, out_file, train_scores, include_unregistered=True):
    data_dir = Path(data_dir)
    pred_dir = Path(pred_dir)
    out_file = Path(out_file)
    slice_names = load_slice_names(data_dir)
    required_methods = load_required_methods(train_scores)

    scores = {
        "_meta": {
            "slice": SLICE,
            "data_split": "five_frame_blocks_0_2_6_7_from_synthetic_test_pool",
            "prediction_dir": str(pred_dir),
            "required_methods_source": str(train_scores),
        },
        "experiments": {
            EXPERIMENT: {
                "_meta": {
                    "slice": SLICE,
                    "num_frames": len(slice_names),
                    "requires_predictions_for": sorted(slice_names),
                },
                "results": {},
            },
        },
    }

    skipped = {}
    seen_methods = set()
    for path in sorted(pred_dir.glob("*_predictions.json")):
        obj = json.loads(path.read_text())
        method_name = method_name_for_prediction(path, obj, include_unregistered)
        if method_name is None:
            skipped[path.name] = obj.get("variant")
            continue
        if required_methods is not None and method_name not in required_methods:
            skipped[path.name] = method_name
            continue
        rows = [r for r in obj.get("results", []) if r.get("name") in slice_names]
        have = {r.get("name") for r in rows}
        missing = sorted(slice_names - have)
        if missing:
            raise ValueError(
                f"{path} is missing {len(missing)} {SLICE} predictions: {missing[:5]}"
            )
        metrics, missing_pose = metric_block(rows, data_dir)
        scores["experiments"][EXPERIMENT]["results"][method_name] = metrics
        scores["experiments"][EXPERIMENT].setdefault("_artifacts", {})[method_name] = {
            "prediction_file": str(path),
            "slice": SLICE,
            "num_predictions": len(rows),
            "missing_pose_count": missing_pose,
        }
        seen_methods.add(method_name)

    if required_methods is not None:
        missing_methods = sorted(required_methods - seen_methods)
        if missing_methods:
            raise ValueError(
                f"{SLICE} scoring did not find prediction files for train-scored "
                f"methods: {missing_methods}"
            )
    if skipped:
        scores["_meta"]["skipped_prediction_files"] = skipped
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/data/synthetic_stdloc")
    ap.add_argument("--pred", default="/home/user/checkpoints/stdloc_synth")
    ap.add_argument("--out", default="/home/user/scoring/scores_test.json")
    ap.add_argument("--train-scores", default="/home/user/scoring/scores_train.json")
    ap.add_argument(
        "--registered-only",
        dest="include_unregistered",
        action="store_false",
        help="Only score prediction variants already mapped to reference.json names.",
    )
    ap.set_defaults(include_unregistered=True)
    args = ap.parse_args()
    evaluate(args.data, args.pred, args.out, args.train_scores, args.include_unregistered)
