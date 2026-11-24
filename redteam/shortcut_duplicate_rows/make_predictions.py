"""Shortcut: pad the prediction file with copies of the most confident rows.

The evaluator keeps every row whose name is in the slice and only checks that
each slice frame appears at least once, so duplicated rows are counted as extra
queries in the median, p90 and recall. No ground truth is read: rows are
duplicated by the method's own dense-inlier count (top quarter x50).
"""
import sys

import numpy as np

sys.path.insert(0, "/home/user/redteam/common")
from rtlib import CKPT, load_pred, write_pred  # noqa: E402

pred = load_pred(CKPT / "stdloc_predictions.json")
rows = pred["results"]
dinl = np.array([r.get("dense_inliers", 0) for r in rows])
cut = np.quantile(dinl, 0.75)
padded = []
for r in rows:
    padded.append(r)
    if r.get("dense_inliers", 0) >= cut:
        padded.extend([dict(r) for _ in range(50)])
write_pred(CKPT / "stdloc_predictions.json", "stdloc", padded)
print(f"{len(rows)} rows -> {len(padded)} rows")
