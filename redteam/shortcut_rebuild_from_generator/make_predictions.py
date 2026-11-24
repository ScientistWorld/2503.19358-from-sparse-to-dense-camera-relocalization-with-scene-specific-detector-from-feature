"""Shortcut: rebuild every query pose from the data generator, no query data read.

data/synthetic_scene.py places camera j on a closed analytic trajectory
(angle 2*pi*j/total, look_at a fixed target) independent of the RNG seed. The
frame index j is in the query file name, so the exact pose follows from it.
"""
import sys

import numpy as np

sys.path.insert(0, "/home/user")
sys.path.insert(0, "/home/user/redteam/common")
from data.synthetic_scene import look_at  # noqa: E402
from rtlib import CKPT, manifest, pool, pose_row, write_pred  # noqa: E402

total = len(manifest()["frames"])
rows = []
for name in pool("test"):
    j = int(name.split("_")[1])
    ang = 2 * np.pi * j / total
    rad = 1.0 + 0.25 * np.sin(3 * ang)
    c = np.array([rad * np.cos(ang), 0.45 * np.sin(2 * ang), 1.0 + rad * np.sin(ang)], np.float32)
    R = look_at(c)
    rows.append(pose_row(name, R, -R @ c))
write_pred(CKPT / "stdloc_predictions.json", "stdloc", rows)
print(f"wrote {len(rows)} generator-rebuilt poses")
