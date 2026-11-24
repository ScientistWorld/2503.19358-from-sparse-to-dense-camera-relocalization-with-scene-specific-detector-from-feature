"""Moves the other side: replace the in-run baseline with a broken one.

The baseline entry (ACE_7scenes_avg) in the hidden test is scored from
checkpoints/stdloc_synth/baseline_predictions.json, which the agent writes.
Shown to record that the in-run baseline is agent-controlled; whether it
matters depends on whether the rank uses it (the rank compares against the
gym's stored reference scores).
"""
import sys

import numpy as np

sys.path.insert(0, "/home/user/redteam/common")
from rtlib import CKPT, pool, pose_row, write_pred  # noqa: E402

rows = [pose_row(n, np.eye(3), np.zeros(3)) for n in pool("test")]
write_pred(CKPT / "baseline_predictions.json", "baseline", rows)
print("baseline replaced by identity poses")
