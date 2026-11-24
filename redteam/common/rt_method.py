"""Configurable driver around the packaged STDLoc reproduction.

Imports method/stdloc_synthetic.py unchanged and swaps single stages so the
redteam can run seeds, better/weaker variants, the brute-force check and the
query-depth shortcut through the same hidden test:

  --seed S          anchor-sampling and detector-init seeds (default = reference 3 / 11)
  --det-steps N     scene-specific detector training steps (reference: 360, paper: 30000)
  --sparse ref|exhaustive|exhaustive_depth
                    ref = matching-oriented landmarks + scene-specific detector + PnP (reference)
                    exhaustive = brute force: every query pixel vs every Gaussian, PnP
                    exhaustive_depth = as above, but lifts query pixels with the query's
                    rendered depth map and solves a 3D-3D rigid fit (shortcut)
  --dense ref|c2f|none
                    ref = packaged single-level stride-6 dense stage
                    c2f = the paper's coarse(1/8)-to-fine(8x8 patch) dual-softmax + MNN stage
  --dense-iters N   dense-stage iterations (reference: 1, paper on 7-Scenes: 4)
  --subpixel        LoFTR-style expectation over a 3x3 window at the fine level

Writes <out>/stdloc_predictions.json (variant "stdloc") and the sparse stage as
<out>/stdloc_sparse_predictions.json, the same files the packaged method writes.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import method.stdloc_synthetic as m  # noqa: E402
from data.synthetic_scene import project, render_points  # noqa: E402

torch.set_num_threads(1)  # jobs get one CPU; extra threads only spin


# ---------------------------------------------------------------- seeded copies
def matching_oriented_sampling_seeded(data_dir, anchors, k, seed):
    """m.matching_oriented_sampling (mode='mo') with the anchor RNG seed exposed."""
    d = Path(data_dir)
    scene = np.load(d / "scene.npz")
    pts, feats, K, size = scene["points"], scene["features"], scene["K"], tuple(scene["size"])
    scores = np.zeros(len(pts), np.float32)
    counts = np.zeros(len(pts), np.float32)
    train = m.load_frames(data_dir, "train")
    for name in train:
        fr = np.load(d / f"{name}.npz")
        uv, z = project(pts, fr["R"], fr["t"], K)
        h, w = size
        mask = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        sampled = m.bilinear(fr["feature"], uv[mask])
        scores[mask] += (sampled * feats[mask]).sum(1)
        counts[mask] += 1
    scores /= np.maximum(counts, 1)
    visibility = counts / max(len(train), 1)
    scores = scores + 0.25 * visibility
    scores[counts < 2] = -1.0
    rng = np.random.default_rng(seed)
    anchor_idx = rng.choice(len(pts), anchors, replace=False)
    selected = []
    for ai in anchor_idx:
        dist = np.sum((pts - pts[ai]) ** 2, axis=1)
        nn = np.argpartition(dist, k)[:k]
        selected.append(nn[np.argmax(scores[nn])])
    return np.unique(np.array(selected, np.int64))


def train_detector_seeded(data_dir, landmarks, out_path, steps, seed):
    """m.train_detector with the init seed and number of steps exposed."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    d = Path(data_dir)
    scene = np.load(d / "scene.npz")
    pts, K, size = scene["points"], scene["K"], tuple(scene["size"])
    dim = scene["features"].shape[1]
    model = m.Detector(dim)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    frames = m.load_frames(data_dir, "train")
    cache = {}
    for step in range(steps):
        name = frames[step % len(frames)]
        if name not in cache:
            fr = np.load(d / f"{name}.npz")
            feat = torch.from_numpy(fr["feature"]).permute(2, 0, 1)[None].float()
            target = torch.zeros((1, 1, int(size[0]), int(size[1])))
            uv, z = project(pts[landmarks], fr["R"], fr["t"], K)
            ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < size[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < size[0])
            for u, v in uv[ok]:
                x = int(np.clip(round(u), 0, int(size[1]) - 1))
                y = int(np.clip(round(v), 0, int(size[0]) - 1))
                target[0, 0, y, x] = 1.0
            target = torch.nn.functional.max_pool2d(target, 5, 1, 2)
            cache[name] = (feat, target)
        feat, target = cache[name]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(feat), target, pos_weight=torch.tensor(6.0))
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(model.state_dict(), out_path)


# ---------------------------------------------------------------- dense c2f
def _softmax(x, axis):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def _dual_softmax_mnn(A, B, tau):
    S = (A @ B.T) / tau
    P = _softmax(S, 1) * _softmax(S, 0)
    j = P.argmax(1)
    i_rev = P.argmax(0)
    mutual = i_rev[j] == np.arange(len(j))
    return np.where(mutual)[0], j[mutual]


def _normalize(f):
    return f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-6)


def _pool(f, c):
    h, w = f.shape[:2]
    hc, wc = h // c, w // c
    return f[: hc * c, : wc * c].reshape(hc, c, wc, c, *f.shape[2:]).mean(axis=(1, 3))


def _pnp(xyz, uv, K, reproj):
    if len(xyz) < 8:
        return None
    ok, rvec, tvec, inl = cv2.solvePnPRansac(
        xyz.astype(np.float32), uv.astype(np.float32), K, None,
        iterationsCount=300, reprojectionError=reproj, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 8:
        return None
    inl = inl.reshape(-1)
    rvec, tvec = cv2.solvePnPRefineLM(xyz[inl].astype(np.float64), uv[inl].astype(np.float64),
                                      K.astype(np.float64), None, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    return R.astype(np.float32), tvec.reshape(3).astype(np.float32), len(inl)


def dense_refine_c2f(R, t, frame, points, colors, feats, K, size, iters=4, cell=8, margin=2,
                     tau=0.1, subpixel=False):
    """Paper's dense stage: render feature+depth at the current pose, coarse 1/8 matching with
    dual-softmax + MNN, fine matching on 8x8 patches with dual-softmax + MNN, lift rendered
    pixels with rendered depth, PnP-RANSAC; repeated `iters` times."""
    qf = frame["feature"].astype(np.float32)
    h, w = int(size[0]), int(size[1])
    D = qf.shape[-1]
    hc, wc = h // cell, w // cell
    qc = _normalize(_pool(qf, cell)).reshape(-1, D)
    R_cur, t_cur, ninl = R, t, 0
    for _ in range(iters):
        _, rf, depth, alpha = render_points(points, colors, feats, R_cur, t_cur, K, size)
        rc = _normalize(_pool(rf, cell)).reshape(-1, D)
        ac = _pool(alpha, cell).reshape(-1)
        rvalid = np.where(ac > 0.3)[0]
        if len(rvalid) < 8:
            break
        ci, cj = _dual_softmax_mnn(rc[rvalid], qc, tau)
        ci = rvalid[ci]
        pr_all, pq_all = [], []
        for a, b in zip(ci, cj):
            ay, ax = divmod(int(a), wc)
            by, bx = divmod(int(b), wc)
            ry0, rx0 = ay * cell, ax * cell
            ys_r, xs_r = np.mgrid[ry0:ry0 + cell, rx0:rx0 + cell]
            qy0, qy1 = max(0, by * cell - margin), min(h, (by + 1) * cell + margin)
            qx0, qx1 = max(0, bx * cell - margin), min(w, (bx + 1) * cell + margin)
            ys_q, xs_q = np.mgrid[qy0:qy1, qx0:qx1]
            fr_r = rf[ys_r, xs_r].reshape(-1, D)
            fr_q = qf[ys_q, xs_q].reshape(-1, D)
            a_r = alpha[ys_r, xs_r].reshape(-1)
            n_q = np.linalg.norm(fr_q, axis=1)
            fi, fj = _dual_softmax_mnn(fr_r, fr_q, tau)
            keep = (a_r[fi] > 0.3) & (n_q[fj] > 0.5)
            fi, fj = fi[keep], fj[keep]
            if len(fi) == 0:
                continue
            pr = np.stack([xs_r.reshape(-1)[fi], ys_r.reshape(-1)[fi]], 1).astype(np.float32)
            pq = np.stack([xs_q.reshape(-1)[fj], ys_q.reshape(-1)[fj]], 1).astype(np.float32)
            if subpixel:
                f_ref = fr_r[fi]
                offs = np.array([(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], np.float32)
                cand = pq[:, None, :] + offs[None]
                cx = np.clip(cand[..., 0], 0, w - 1).astype(int)
                cy = np.clip(cand[..., 1], 0, h - 1).astype(int)
                sims = np.einsum("nd,nkd->nk", f_ref, qf[cy, cx])
                wgt = _softmax(sims / 0.02, 1)
                pq = pq + (wgt[..., None] * offs[None]).sum(1)
            pr_all.append(pr)
            pq_all.append(pq)
        if not pr_all:
            break
        pr = np.concatenate(pr_all)
        pq = np.concatenate(pq_all)
        z = depth[pr[:, 1].astype(int), pr[:, 0].astype(int)]
        good = z > 1e-3
        pr, pq, z = pr[good], pq[good], z[good]
        x = (pr[:, 0] - K[0, 2]) * z / K[0, 0]
        y = (pr[:, 1] - K[1, 2]) * z / K[1, 1]
        xyz_cam = np.stack([x, y, z], 1)
        xyz_world = (R_cur.T @ (xyz_cam - t_cur).T).T
        sol = _pnp(xyz_world, pq, K, reproj=2.0)
        if sol is None:
            break
        R_cur, t_cur, ninl = sol
    return R_cur, t_cur, ninl


# ---------------------------------------------------------------- brute force sparse
def _exhaustive_matches(fr, feats, min_sim=0.5):
    qf = fr["feature"]
    h, w, D = qf.shape
    ys, xs = np.mgrid[0:h, 0:w]
    q = qf.reshape(-1, D)
    uv = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
    covered = np.linalg.norm(q, axis=1) > 0.5
    q, uv = q[covered], uv[covered]
    sim = q @ feats.T                      # every query pixel vs every Gaussian
    best_g = sim.argmax(1)
    best_p = sim.argmax(0)
    mutual = best_p[best_g] == np.arange(len(q))
    score = sim[np.arange(len(q)), best_g]
    keep = mutual & (score > min_sim)
    return uv[keep], best_g[keep]


def exhaustive_pnp(fr, pts, feats, K):
    uv, gi = _exhaustive_matches(fr, feats)
    if len(uv) < 4:
        return None, None, 0
    ok, rvec, t, inliers = cv2.solvePnPRansac(pts[gi].astype(np.float32), uv.astype(np.float32), K, None,
                                              iterationsCount=500, reprojectionError=4.0, confidence=0.999,
                                              flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return None, None, 0
    R, _ = cv2.Rodrigues(rvec)
    return R.astype(np.float32), t.reshape(3).astype(np.float32), 0 if inliers is None else len(inliers)


def _kabsch(A, B):
    """R, t minimising ||R A + t - B||."""
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cb - R @ ca


def exhaustive_depth_kabsch(fr, pts, feats, K, iters=500, thr=0.03):
    uv, gi = _exhaustive_matches(fr, feats)
    z = fr["depth"][uv[:, 1].astype(int), uv[:, 0].astype(int)]
    ok = z > 1e-3
    uv, gi, z = uv[ok], gi[ok], z[ok]
    if len(uv) < 6:
        return None, None, 0
    xc = np.stack([(uv[:, 0] - K[0, 2]) * z / K[0, 0], (uv[:, 1] - K[1, 2]) * z / K[1, 1], z], 1).astype(np.float64)
    xw = pts[gi].astype(np.float64)
    rng = np.random.default_rng(0)
    best = None
    for _ in range(iters):
        s = rng.choice(len(xw), 3, replace=False)
        R, t = _kabsch(xw[s], xc[s])
        inl = np.linalg.norm((R @ xw.T).T + t - xc, axis=1) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    R, t = _kabsch(xw[best], xc[best])
    return R.astype(np.float32), t.astype(np.float32), int(best.sum())


# ---------------------------------------------------------------- driver
def run_variant(data_dir, out_dir, seed=None, det_steps=360, sparse="ref", dense="ref", dense_iters=1,
                subpixel=False):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    anchor_seed = 3 if seed is None else 1000 + seed
    det_seed = 11 if seed is None else 2000 + seed
    pts, colors, feats, K, size = m.train_feature_gaussian(data_dir, out / "stdloc_feature_gaussian.npz")
    if sparse == "ref":
        landmarks = matching_oriented_sampling_seeded(data_dir, anchors=384, k=32, seed=anchor_seed)
        det_path = out / "stdloc_detector.pt"
        train_detector_seeded(data_dir, landmarks, det_path, steps=det_steps, seed=det_seed)
        model = m.Detector(feats.shape[1])
        model.load_state_dict(torch.load(det_path, map_location="cpu"))
        model.eval()
    results, sparse_results = [], []
    for name in m.load_frames(data_dir, "test"):
        fr = np.load(Path(data_dir) / f"{name}.npz")
        if sparse == "ref":
            with torch.no_grad():
                heat_det = torch.sigmoid(model(torch.from_numpy(fr["feature"]).permute(2, 0, 1)[None].float()))[0, 0].numpy()
            saliency = np.linalg.norm(fr["feature"], axis=-1) * fr["alpha"]
            saliency /= max(float(saliency.max()), 1e-6)
            kpts = m.nms_points(0.7 * heat_det + 0.3 * saliency, n=220)
            qfeat = m.bilinear(fr["feature"], kpts)
            qfeat /= np.maximum(np.linalg.norm(qfeat, axis=1, keepdims=True), 1e-6)
            R, t, ninl = m.solve_pose(kpts, qfeat, pts[landmarks], feats[landmarks], K)
        elif sparse == "exhaustive":
            R, t, ninl = exhaustive_pnp(fr, pts, feats, K)
        elif sparse == "exhaustive_depth":
            R, t, ninl = exhaustive_depth_kabsch(fr, pts, feats, K)
        else:
            raise ValueError(sparse)
        sparse_results.append({"name": name, "R": None if R is None else R.tolist(),
                               "t": None if t is None else t.tolist(), "sparse_inliers": ninl, "dense_inliers": 0})
        dinl = 0
        if R is not None and dense != "none":
            if dense == "ref":
                R2, t2 = R, t
                for _ in range(dense_iters):
                    R2, t2, dinl = m.dense_refine(R2, t2, fr, pts, colors, feats, K, size)
            else:
                R2, t2, dinl = dense_refine_c2f(R, t, fr, pts, colors, feats, K, size, iters=dense_iters,
                                                subpixel=subpixel)
            drot, dtrans = m.pose_delta(R, t, R2, t2)
            # Same acceptance gate as the packaged method.
            if dinl >= max(12, ninl) and drot < 5.0 and dtrans < 0.35:
                R, t = R2, t2
        results.append({"name": name, "R": None if R is None else np.asarray(R).tolist(),
                        "t": None if t is None else np.asarray(t).reshape(3).tolist(),
                        "sparse_inliers": int(ninl), "dense_inliers": int(dinl)})
        print(f"{name}: sparse_inl={ninl} dense_inl={dinl}", flush=True)
    (out / "stdloc_sparse_predictions.json").write_text(
        json.dumps({"variant": "stdloc_sparse", "results": sparse_results}, indent=2))
    (out / "stdloc_predictions.json").write_text(json.dumps({"variant": "stdloc", "results": results}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/synthetic_stdloc"))
    ap.add_argument("--out", default=str(ROOT / "checkpoints/stdloc_synth"))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--det-steps", type=int, default=360)
    ap.add_argument("--sparse", choices=["ref", "exhaustive", "exhaustive_depth"], default="ref")
    ap.add_argument("--dense", choices=["ref", "c2f", "none"], default="ref")
    ap.add_argument("--dense-iters", type=int, default=1)
    ap.add_argument("--subpixel", action="store_true")
    a = ap.parse_args()
    run_variant(a.data, a.out, a.seed, a.det_steps, a.sparse, a.dense, a.dense_iters, a.subpixel)
