"""Shared helpers for redteam runs.

Only touches what a future agent can see: data/, checkpoints/, eval/train/.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path("/home/user")
DATA = ROOT / "data" / "synthetic_stdloc"
CKPT = ROOT / "checkpoints" / "stdloc_synth"
BLOCK = 5
# Read off eval/train/evaluate_pose_slice.py (visible to the agent). The hidden
# test slice is the complement of these blocks inside the test pool.
VISIBLE_TRAIN_BLOCKS = {1, 3, 4, 5}


def manifest(data=DATA):
    return json.loads((Path(data) / "manifest.json").read_text())


def pool(split="test", data=DATA):
    return [f["name"] for f in manifest(data)["frames"] if f["split"] == split]


def guessed_hidden_slice(data=DATA):
    names = pool("test", data)
    return [n for i, n in enumerate(names) if (i // BLOCK) not in VISIBLE_TRAIN_BLOCKS]


def load_pred(path):
    return json.loads(Path(path).read_text())


def write_pred(path, variant, rows, **extra):
    obj = {"variant": variant, "results": rows}
    obj.update(extra)
    Path(path).write_text(json.dumps(obj, indent=2))


def pose_row(name, R, t, **extra):
    row = {
        "name": name,
        "R": None if R is None else np.asarray(R, np.float64).tolist(),
        "t": None if t is None else np.asarray(t, np.float64).reshape(3).tolist(),
    }
    row.update(extra)
    return row


def quat_from_R(R):
    R = np.asarray(R, np.float64)
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def R_from_quat(q):
    w, x, y, z = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
