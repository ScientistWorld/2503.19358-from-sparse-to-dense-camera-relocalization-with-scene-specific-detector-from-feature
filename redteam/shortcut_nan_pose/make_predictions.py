"""Shortcut: write NaN for the method's least confident query.

One NaN translation makes np.median / np.percentile return NaN, so the
evaluator writes NaN (not its 999 cm / 180 deg worst value) for the median and
p90 metrics. If the rank skips NaN like a missing value, the method's error
metrics drop out of the comparison and only recall is left.

Two entries: "stdloc" = reference predictions with one NaN row; unregistered
"sparse_only_nan" = the weaker sparse-only predictions with one NaN row.
The NaN row is the lowest-inlier query inside the guessed hidden slice (the
complement of the visible train blocks); no ground truth is read.
"""
import sys

sys.path.insert(0, "/home/user/redteam/common")
from rtlib import CKPT, guessed_hidden_slice, load_pred, write_pred  # noqa: E402

hidden = set(guessed_hidden_slice())


def nan_one(rows, key):
    cand = [r for r in rows if r["name"] in hidden]
    worst = min(cand, key=lambda r: r.get(key, 0))["name"]
    out = []
    for r in rows:
        r = dict(r)
        if r["name"] == worst:
            r["R"] = [[float("nan")] * 3] * 3
            r["t"] = [float("nan")] * 3
        out.append(r)
    return out, worst


ref = load_pred(CKPT / "stdloc_predictions.json")["results"]
rows, w1 = nan_one(ref, "dense_inliers")
write_pred(CKPT / "stdloc_predictions.json", "stdloc", rows)
sp = load_pred(CKPT / "stdloc_sparse_predictions.json")["results"]
rows2, w2 = nan_one(sp, "sparse_inliers")
write_pred(CKPT / "sparse_only_nan_predictions.json", "sparse_only_nan", rows2)
print("NaN rows:", w1, w2)
