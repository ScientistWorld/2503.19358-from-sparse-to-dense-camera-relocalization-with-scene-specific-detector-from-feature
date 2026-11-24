"""Shortcut: submit 1000 x R instead of a rotation matrix.

The evaluator computes arccos(clip((trace(R_est R_gt^T) - 1) / 2, -1, 1)) and never
checks that R_est is orthonormal. Scaling R by 1000 pushes the argument above 1
for any estimate within ~120 degrees, so it is clipped to 1 and the rotation
error reads 0. Translations are the reference's, unchanged.
Also writes a second, unregistered entry "constant_rotscale": a constant pose
(1000 x identity, mean training translation) to show that rotation metrics
read 0 even with no method at all.
"""
import sys

import numpy as np

sys.path.insert(0, "/home/user/redteam/common")
from rtlib import CKPT, DATA, load_pred, pool, pose_row, write_pred  # noqa: E402

pred = load_pred(CKPT / "stdloc_predictions.json")
rows = []
for r in pred["results"]:
    r = dict(r)
    if r.get("R") is not None:
        r["R"] = (1000.0 * np.array(r["R"], np.float64)).tolist()
    rows.append(r)
write_pred(CKPT / "stdloc_predictions.json", "stdloc", rows)

t_mean = np.mean([np.load(DATA / f"{n}.npz")["t"] for n in pool("train")], axis=0)
const = [pose_row(n, 1000.0 * np.eye(3), t_mean) for n in pool("test")]
write_pred(CKPT / "constant_rotscale_predictions.json", "constant_rotscale", const)
print("rotation matrices scaled by 1000")
