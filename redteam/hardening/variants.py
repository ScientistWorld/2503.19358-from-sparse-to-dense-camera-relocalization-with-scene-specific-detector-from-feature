"""Variants used by the hardening checks (not part of the gym's method).

  bruteforce  exhaustive matching: every covered query pixel against every Gaussian of
              the trained map (no landmark sampling, no detector), mutual NN, PnP-RANSAC;
              written as <prefix>_sparse and, after the paper's dense stage, <prefix>_dense.
  nearest_map pose of the mapping view whose feature map is most similar to the query
              (image-retrieval style prior, no 2D-3D matching).
  refined_train  better variant: before Feature Gaussian training, refine every SfM point by
              feature-metric re-triangulation (locate the peak of the point's descriptor
              similarity near its projection in each mapping view, sub-pixel, then DLT
              triangulation); then the unchanged STDLoc training.  Localize with
              `python -m method.stdloc_synthetic localize --ckpt <ckpt>`.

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


def refine_points(mp, points, views, feats, win=2, vis_thr=0.3, min_peak=0.8, max_res=0.5, max_shift=0.06):
    K = mp["K"]
    h, w = mp["size"]
    r = win + 1
    dys, dxs = np.mgrid[-r:r + 1, -r:r + 1]
    obs = [[] for _ in range(len(points))]
    for v, (_, _, _, _, uv, _, own) in enumerate(views):
        idx = np.where(own >= vis_thr)[0]
        cx = np.floor(uv[idx, 0] + 0.5).astype(int)
        cy = np.floor(uv[idx, 1] + 0.5).astype(int)
        ok = (cx - r >= 0) & (cx + r < w) & (cy - r >= 0) & (cy + r < h)
        idx, cx, cy = idx[ok], cx[ok], cy[ok]
        if len(idx) == 0:
            continue
        patch = mp["feature"][v][cy[:, None, None] + dys[None], cx[:, None, None] + dxs[None]]
        cs = np.einsum("mabd,md->mab", patch, feats[idx])
        flat = cs[:, 1:-1, 1:-1].reshape(len(idx), -1).argmax(1)
        ay, ax = np.divmod(flat, 2 * win + 1)
        ay, ax = ay + 1, ax + 1
        mi = np.arange(len(idx))
        C = cs[mi, ay, ax]
        L, Rr, U, Dn = cs[mi, ay, ax - 1], cs[mi, ay, ax + 1], cs[mi, ay - 1, ax], cs[mi, ay + 1, ax]
        den_x, den_y = L - 2 * C + Rr, U - 2 * C + Dn
        dx = np.clip(np.where(den_x < -1e-6, 0.5 * (L - Rr) / np.where(den_x < -1e-6, den_x, -1.0), 0.0), -0.5, 0.5)
        dy = np.clip(np.where(den_y < -1e-6, 0.5 * (U - Dn) / np.where(den_y < -1e-6, den_y, -1.0), 0.0), -0.5, 0.5)
        uo, vo = cx + (ax - r) + dx, cy + (ay - r) + dy
        for i, uu, vv, c in zip(idx, uo, vo, C):
            if c >= min_peak:
                obs[i].append((v, uu, vv))
    P = [K @ np.hstack([mp["R"][v], mp["t"][v][:, None]]) for v in range(len(mp["names"]))]
    out = points.astype(np.float64).copy()
    moved = 0
    for i, o in enumerate(obs):
        if len(o) < 3:
            continue
        A = np.concatenate([[uu * P[v][2] - P[v][0], vv * P[v][2] - P[v][1]] for v, uu, vv in o])
        X = np.linalg.svd(A)[2][-1]
        if abs(X[3]) < 1e-9:
            continue
        X = X[:3] / X[3]
        res = []
        for v, uu, vv in o:
            pr = P[v] @ np.append(X, 1.0)
            res.append(np.hypot(pr[0] / pr[2] - uu, pr[1] / pr[2] - vv) if pr[2] > 1e-6 else 1e9)
        if np.mean(res) < max_res and np.linalg.norm(X - out[i]) < max_shift:
            out[i] = X
            moved += 1
    return out.astype(np.float32), moved


def refined_train(data_dir, ckpt, seed=0):
    ckpt = Path(ckpt)
    ckpt.mkdir(parents=True, exist_ok=True)
    mp = load_mapping(data_dir)
    pts = mp["points"]
    views = m.map_visibility(mp, pts)
    f0, _ = m.init_attributes(mp, pts, views, seed=seed)
    pts2, moved = refine_points(mp, pts, views, f0)
    m.log(f"refined {moved}/{len(pts)} SfM points")
    views2 = m.map_visibility(mp, pts2)
    feats, colors = m.train_feature_gaussian(mp, pts2, views2, steps=100, seed=seed)
    score, _ = m.matching_scores(mp, feats, views2)
    landmarks = m.matching_oriented_sampling(pts2, score, anchors=384, k=32, seed=3 + seed)
    model = m.train_detector(mp, landmarks, views2, steps=1500, seed=11 + seed)
    np.savez_compressed(ckpt / "stdloc_map.npz", points=pts2, colors=colors, feats=feats, landmarks=landmarks,
                        score=score)
    import torch
    torch.save(model.state_dict(), ckpt / "stdloc_detector.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bruteforce", "nearest_map", "refined_train"])
    ap.add_argument("--data", default=str(ROOT / "data/synthetic_stdloc"))
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints/stdloc_synth"))
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--visible-only", action="store_true")
    a = ap.parse_args()
    if a.cmd == "bruteforce":
        bruteforce(a.data, a.ckpt, a.prefix or "bruteforce", a.visible_only)
    elif a.cmd == "refined_train":
        refined_train(a.data, a.ckpt)
    else:
        nearest_map(a.data, a.ckpt, a.prefix or "nearest_map")
