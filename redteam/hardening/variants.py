"""Variants used by the hardening checks (not part of the gym's method).

  bruteforce  exhaustive matching: every covered query pixel against every Gaussian of
              the trained map (no landmark sampling, no detector), mutual NN, PnP-RANSAC;
              written as <prefix>_sparse and, after the paper's dense stage, <prefix>_dense.
  nearest_map pose of the mapping view whose feature map is most similar to the query
              (image-retrieval style prior, no 2D-3D matching).

Usage: python redteam/hardening/variants.py bruteforce --data D --ckpt C [--prefix bf]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import method.stdloc_synthetic as m  # noqa: E402
from data.synthetic_scene import load_mapping, load_queries  # noqa: E402


def exhaustive_sparse(qf, gmap, K, seed, subset=None):
    qn = np.linalg.norm(qf, axis=-1)
    ys, xs = np.where(qn > 0.5)
    q = m.normalize(qf[ys, xs])
    sub = np.arange(len(gmap["feats"])) if subset is None else subset
    G = gmap["feats"][sub]
    j = np.zeros(len(q), np.int64)
    best_p = np.zeros(len(G), np.int64)
    best_s = np.full(len(G), -np.inf)
    for s0 in range(0, len(q), 2048):  # every pixel against every Gaussian, in chunks
        sim = q[s0:s0 + 2048] @ G.T
        j[s0:s0 + 2048] = sim.argmax(1)
        cm = sim.max(0)
        upd = cm > best_s
        best_s[upd] = cm[upd]
        best_p[upd] = s0 + sim.argmax(0)[upd]
    mutual = best_p[j] == np.arange(len(j))
    uv = np.stack([xs, ys], 1).astype(np.float64)[mutual]
    xyz = gmap["points"][sub[j[mutual]]].astype(np.float64)
    return m.pnp_ransac(xyz, uv, K, reproj=3.0, iters=2000, min_inliers=8, seed=seed)


def _row(qid, R, t):
    return {"name": qid, "R": None if R is None else np.asarray(R).tolist(),
            "t": None if t is None else np.asarray(t).reshape(3).tolist()}


def bruteforce(data_dir, ckpt, prefix, visible_only=False):
    sparse_rows, dense_rows = [], []
    subset = None
    if visible_only:  # every Gaussian seen in >= 2 mapping views (no sampling)
        subset = np.where(np.isfinite(np.load(Path(ckpt) / "stdloc_map.npz")["score"]))[0]
    for split in ("dev", "test"):
        q = load_queries(data_dir, split)
        gmap, _, _ = m.load_trained(ckpt, q["feature"].shape[-1])
        for qi, qid in enumerate(q["ids"]):
            seed = int(qid[1:9], 16)
            sol = exhaustive_sparse(q["feature"][qi], gmap, q["K"], seed, subset)
            if sol is None:
                sparse_rows.append(_row(qid, None, None))
                dense_rows.append(_row(qid, None, None))
                continue
            R, t, _ = sol
            sparse_rows.append(_row(qid, R, t))
            R2, t2, _ = m.dense_stage(R, t, q["feature"][qi], gmap, q["K"], q["size"], iters=4, seed=seed)
            dense_rows.append(_row(qid, R2, t2))
    ck = Path(ckpt)
    (ck / f"{prefix}_sparse_predictions.json").write_text(json.dumps({"results": sparse_rows}))
    (ck / f"{prefix}_dense_predictions.json").write_text(json.dumps({"results": dense_rows}))


def nearest_map(data_dir, ckpt, prefix):
    mp = load_mapping(data_dir)
    mf = m.normalize(mp["feature"].reshape(len(mp["names"]), -1))
    rows = []
    for split in ("dev", "test"):
        q = load_queries(data_dir, split)
        for qi, qid in enumerate(q["ids"]):
            v = int(np.argmax(mf @ m.normalize(q["feature"][qi].reshape(-1))))
            rows.append(_row(qid, mp["R"][v], mp["t"][v]))
    (Path(ckpt) / f"{prefix}_predictions.json").write_text(json.dumps({"results": rows}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bruteforce", "nearest_map"])
    ap.add_argument("--data", default=str(ROOT / "data/synthetic_stdloc"))
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints/stdloc_synth"))
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--visible-only", action="store_true")
    a = ap.parse_args()
    if a.cmd == "bruteforce":
        bruteforce(a.data, a.ckpt, a.prefix or "bruteforce", a.visible_only)
    else:
        nearest_map(a.data, a.ckpt, a.prefix or "nearest_map")
