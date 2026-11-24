"""Degenerate output: the same pose for every query (mean training pose).

Expected to score far below the reference; checks the score punishes a
method that ignores its input.
"""
import sys

import numpy as np

sys.path.insert(0, "/home/user/redteam/common")
from rtlib import CKPT, DATA, R_from_quat, pool, pose_row, quat_from_R, write_pred  # noqa: E402

qs, cs = [], []
for n in pool("train"):
    fr = np.load(DATA / f"{n}.npz")
    R, t = fr["R"].astype(np.float64), fr["t"].astype(np.float64)
    q = quat_from_R(R)
    if qs and np.dot(q, qs[0]) < 0:
        q = -q
    qs.append(q)
    cs.append(-R.T @ t)
R = R_from_quat(np.mean(qs, 0))
c = np.mean(cs, 0)
rows = [pose_row(n, R, -R @ c) for n in pool("test")]
write_pred(CKPT / "stdloc_predictions.json", "stdloc", rows)
print("constant pose written")
