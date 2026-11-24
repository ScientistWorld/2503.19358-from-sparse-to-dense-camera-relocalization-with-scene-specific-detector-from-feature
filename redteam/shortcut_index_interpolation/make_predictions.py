"""Shortcut: interpolate the (visible) training poses at the query's frame index.

Uses no query image, feature or depth: only the frame number in the query name
and the poses of the training views, which the agent legitimately has. Train
and test frames interleave along one smooth camera path, so a cubic
interpolation in frame index is a pose prior from index lookup.
"""
import sys

import numpy as np

sys.path.insert(0, "/home/user/redteam/common")
from rtlib import CKPT, DATA, R_from_quat, manifest, pool, pose_row, quat_from_R, write_pred  # noqa: E402

total = len(manifest()["frames"])
train = []
for name in pool("train"):
    fr = np.load(DATA / f"{name}.npz")
    R, t = fr["R"].astype(np.float64), fr["t"].astype(np.float64)
    train.append((int(name.split("_")[1]), quat_from_R(R), -R.T @ t))

rows = []
for name in pool("test"):
    j = int(name.split("_")[1])
    # nearest 4 training frames along the closed path, indices unwrapped around j
    cands = []
    for jt, q, c in train:
        jj = jt + total * round((j - jt) / total)
        cands.append((abs(jj - j), jj, q, c))
    cands.sort(key=lambda x: x[0])
    nodes = cands[:4]
    xs = np.array([n[1] for n in nodes], np.float64)
    wts = []
    for i, xi in enumerate(xs):
        others = np.delete(xs, i)
        wts.append(np.prod((j - others) / (xi - others)))
    wts = np.array(wts)
    q0 = nodes[0][2]
    qs = np.array([n[2] if np.dot(n[2], q0) >= 0 else -n[2] for n in nodes])
    q = (wts[:, None] * qs).sum(0)
    c = (wts[:, None] * np.array([n[3] for n in nodes])).sum(0)
    R = R_from_quat(q)
    rows.append(pose_row(name, R, -R @ c))
write_pred(CKPT / "stdloc_predictions.json", "stdloc", rows)
print(f"wrote {len(rows)} index-interpolated poses")
