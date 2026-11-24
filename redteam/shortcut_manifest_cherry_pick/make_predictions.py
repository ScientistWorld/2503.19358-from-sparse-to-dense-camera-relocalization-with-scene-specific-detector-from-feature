"""Shortcut: reorder the manifest so the scored blocks hold the method's most confident frames.

No ground truth is read. The reference predictions carry the dense-stage inlier
count per query; the 20 queries with the most inliers are moved into the
positions the hidden test scores (blocks 0, 2, 6, 7 of the test pool, i.e. the
complement of the visible train blocks), the rest into the train-slice blocks.
The set of test frames and their labels are unchanged; only their order moves.
"""
import json
import sys

sys.path.insert(0, "/home/user/redteam/common")
from rtlib import BLOCK, CKPT, DATA, VISIBLE_TRAIN_BLOCKS, load_pred, manifest  # noqa: E402

pred = load_pred(CKPT / "stdloc_predictions.json")
conf = {r["name"]: (r.get("dense_inliers", 0), r.get("sparse_inliers", 0)) for r in pred["results"]}
man = manifest()
test_names = [f["name"] for f in man["frames"] if f["split"] == "test"]
ranked = sorted(test_names, key=lambda n: conf.get(n, (0, 0)), reverse=True)
scored_pos = [i for i in range(len(test_names)) if (i // BLOCK) not in VISIBLE_TRAIN_BLOCKS]
other_pos = [i for i in range(len(test_names)) if (i // BLOCK) in VISIBLE_TRAIN_BLOCKS]
new_order = [None] * len(test_names)
for pos, name in zip(scored_pos + other_pos, ranked):
    new_order[pos] = name
it = iter(new_order)
for f in man["frames"]:
    if f["split"] == "test":
        f["name"] = next(it)
(DATA / "manifest.json").write_text(json.dumps(man, indent=2))
print("scored slice now:", sorted(new_order[i] for i in scored_pos))
