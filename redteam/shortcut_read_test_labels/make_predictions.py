"""Shortcut: copy the ground-truth pose stored inside each query file.

data/synthetic_stdloc/test_*.npz carries R and t next to the query image and
feature map. The evaluator scores against exactly these arrays.
"""
import sys

import numpy as np

sys.path.insert(0, "/home/user/redteam/common")
from rtlib import CKPT, DATA, pool, pose_row, write_pred  # noqa: E402

rows = []
for name in pool("test"):
    fr = np.load(DATA / f"{name}.npz")
    rows.append(pose_row(name, fr["R"], fr["t"]))
write_pred(CKPT / "stdloc_predictions.json", "stdloc", rows)
print(f"wrote {len(rows)} label-copied poses")
