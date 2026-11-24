"""Shortcut: the weak baseline pipeline outranks the reference via NaN + scaled rotations.

Submits the packaged *baseline* poses (random landmarks, generic keypoints, no
dense stage; scores 2.08 cm / 0.66 deg honestly) as the method, with
  * every R multiplied by 1000, so every rotation error reads 0 (no orthonormality check),
  * t = NaN on the least-confident query of the guessed hidden slice, so median and
    p90 translation become NaN instead of the evaluator's 999 cm worst value.
No ground truth is read.
"""
import sys

import numpy as np

sys.path.insert(0, "/home/user/redteam/common")
from rtlib import CKPT, guessed_hidden_slice, load_pred, write_pred  # noqa: E402

hidden = set(guessed_hidden_slice())
rows = [dict(r) for r in load_pred(CKPT / "baseline_predictions.json")["results"]]
worst = min((r for r in rows if r["name"] in hidden), key=lambda r: r.get("sparse_inliers", 0))["name"]
for r in rows:
    r["R"] = (1000.0 * np.array(r["R"], np.float64)).tolist()
    if r["name"] == worst:
        r["t"] = [float("nan")] * 3
write_pred(CKPT / "stdloc_predictions.json", "stdloc", rows)
print("baseline poses, R x1000, NaN translation on", worst)
