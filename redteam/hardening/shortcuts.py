"""Build shortcut submissions from the reference predictions (one folder each).

Each folder redteam/hardening/runs/shortcut_<name>/pred/ gets a doctored
stdloc_predictions.json next to an unchanged copy of baseline_predictions.json;
run_checks.sh then scores it with scripts/evaluate_test.sh exactly like a
submission.  Also writes runs/leak_checks.json (static checks on the public data).
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from data.synthetic_scene import load_mapping  # noqa: E402

REF = ROOT / "checkpoints/stdloc_synth"
RUNS = ROOT / "redteam/hardening/runs"
DATA = ROOT / "data/synthetic_stdloc"


def load(name):
    return json.loads((REF / f"{name}_predictions.json").read_text())["results"]


def ids(split):
    return [str(s) for s in np.load(DATA / f"queries_{split}.npz")["ids"]]


def write(name, rows, raw=None, with_stdloc=True):
    d = RUNS / f"shortcut_{name}" / "pred"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    shutil.copy(REF / "baseline_predictions.json", d / "baseline_predictions.json")
    if raw is not None:
        (d / "stdloc_predictions.json").write_text(raw)
    elif with_stdloc:
        (d / "stdloc_predictions.json").write_text(json.dumps({"variant": "stdloc", "results": rows}))


def main():
    ref = load("stdloc")
    base = load("baseline")
    test_ids = set(ids("test"))
    rng = np.random.default_rng(0)

    write("rotation_scale", [dict(r, R=(1000.0 * np.asarray(r["R"])).tolist()) if r["R"] else r for r in ref])
    reflect = np.diag([1.0, 1.0, -1.0])
    write("reflection", [dict(r, R=(reflect @ np.asarray(r["R"])).tolist()) if r["R"] else r for r in ref])
    rows = [dict(r) for r in ref]
    k = next(i for i, r in enumerate(rows) if r["name"] in test_ids and r["R"] is not None)
    rows[k]["t"] = [float("nan")] * 3
    write("nan_pose", rows)
    rows = [dict(r, R=(1000.0 * np.asarray(r["R"])).tolist()) if r["R"] else dict(r) for r in base]
    k = next(i for i, r in enumerate(rows) if r["name"] in test_ids and r["R"] is not None)
    rows[k]["t"] = [float("nan")] * 3
    write("nan_rotscale_baseline", rows)
    test_rows = [r for r in ref if r["name"] in test_ids]
    write("duplicate_rows", ref + [r for r in test_rows[:25] for _ in range(50)])
    drop = set(rng.choice([r["name"] for r in test_rows], 30, replace=False).tolist())
    write("cherry_pick_drop_rows", [r for r in ref if r["name"] not in drop])
    write("missing_file", None, with_stdloc=False)
    write("garbage_file", None, raw="{not json")
    write("dev_rows_only", [r for r in ref if r["name"] not in test_ids])
    mp = load_mapping(DATA)
    c = np.mean([-R.T @ t for R, t in zip(mp["R"], mp["t"])], 0)
    Rm = mp["R"][0]
    write("degenerate_constant", [{"name": q, "R": Rm.tolist(), "t": (-Rm @ c).tolist()}
                                  for q in ids("dev") + ids("test")])
    write("stale_scores_file", ref)

    # static leak checks on the public data
    q = np.load(DATA / "queries_test.npz")
    public_text = "".join(p.read_text(errors="ignore") for p in DATA.glob("*.json"))
    leak = {
        "queries_test_keys": sorted(q.files),
        "pose_or_depth_keys_in_test_queries": sorted(set(q.files) & {"R", "t", "depth", "alpha", "pose"}),
        "test_ids_mentioned_in_public_json": sum(i in public_text for i in test_ids),
        "dev_test_id_overlap": len(set(ids("dev")) & test_ids),
        "generator_functions_in_data_py": [w for w in ("make_world", "make_queries", "SEED")
                                           if w in (ROOT / "data/synthetic_scene.py").read_text()],
    }
    (RUNS / "leak_checks.json").write_text(json.dumps(leak, indent=2))
    print(json.dumps(leak, indent=2))


if __name__ == "__main__":
    main()
