"""STDLoc (sparse-to-dense relocalization from Feature Gaussian Splatting) on the
synthetic benchmark in data/synthetic_stdloc.

Paper stages and where they are implemented:

  Sec 3.1  Feature Gaussian training   train_feature_gaussian(): colour and feature
           attributes of Gaussians initialised at the SfM points are optimised through
           the splat renderer with L = (0.8 L1 + 0.2 D-SSIM)(RGB) + L1(feature)
           (Eq. 1-3, lambda=0.2, alpha=beta=1); features are L2-normalised before and
           after blending (Eq. 10).  Geometry (centre, scale, opacity) is kept fixed.
  Sec 3.2  Matching-oriented sampling  matching_oriented_sampling(): Eq. 4 score
           (mean cosine between the trained Gaussian feature and the mapping-view
           feature at its projection, over views where it is visible), random anchors,
           k nearest Gaussians per anchor, keep the best-scoring one.
  Sec 3.3  Scene-specific detector     Detector / train_detector(): 4-layer SiLU CNN on
           the feature map, BCE against projected landmark heatmaps, Adam + cosine decay;
           NMS (radius 4) at inference.
  Sec 3.4  Sparse stage                sparse_stage(): nearest-landmark matching of the
           detected keypoint descriptors, PnP + RANSAC (+ LM on inliers).
           Dense stage                 dense_stage(): render feature + depth maps at the
           current pose, coarse (1/8) dual-softmax + MNN matching, fine 8x8 patch
           dual-softmax + MNN matching, lift rendered pixels with rendered depth,
           PnP + RANSAC; 4 iterations (the paper's 7-Scenes setting).

Usage
  python -m method.stdloc_synthetic train    --data D --ckpt C
  python -m method.stdloc_synthetic localize --data D --ckpt C [--variant stdloc]
  python -m method.stdloc_synthetic run      --data D --ckpt C          (both)

`localize` writes <ckpt>/<variant>_predictions.json with one pose per dev and test
query: {"variant": ..., "results": [{"name": id, "R": 3x3, "t": 3}, ...]}.
"""
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as Fnn
from torch import nn

from data.synthetic_scene import (SPLAT_PEAK_OPACITY, SPLAT_SIGMA_PX, load_mapping, load_queries, project,
                                  render_points)

torch.set_num_threads(1)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def normalize(f, axis=-1):
    return f / np.maximum(np.linalg.norm(f, axis=axis, keepdims=True), 1e-6)


def bilinear(fmap, uv):
    h, w = fmap.shape[:2]
    x = np.clip(uv[:, 0], 0, w - 1)
    y = np.clip(uv[:, 1], 0, h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.clip(x0 + 1, 0, w - 1), np.clip(y0 + 1, 0, h - 1)
    wx, wy = (x - x0)[:, None], (y - y0)[:, None]
    return ((1 - wx) * (1 - wy) * fmap[y0, x0] + wx * (1 - wy) * fmap[y0, x1]
            + (1 - wx) * wy * fmap[y1, x0] + wx * wy * fmap[y1, x1])


# --------------------------------------------------------------------------- Sec 3.1 Feature Gaussian
def splat_weights(points, R, t, K, size, sigma=SPLAT_SIGMA_PX, opacity=SPLAT_PEAK_OPACITY):
    """Per-pixel compositing weights of every Gaussian (fixed geometry), exactly as
    data.synthetic_scene.render_points blends them.  Returns sparse (pixel, gaussian,
    weight) triplets, the accumulated alpha, and each Gaussian's own weight at the pixel
    containing its centre (used as its visibility in that view)."""
    h, w = size
    uv, z = project(points, R, t, K)
    alpha = np.zeros((h, w), np.float32)
    own = np.zeros(len(points), np.float32)
    rows, cols, vals = [], [], []
    radius = int(math.ceil(3 * sigma))
    for i in np.argsort(z, kind="stable"):
        if z[i] <= 1e-3:
            continue
        u, v = uv[i]
        if u < -radius or v < -radius or u >= w + radius or v >= h + radius:
            continue
        fu, fv = int(math.floor(u)), int(math.floor(v))
        x0, x1 = max(0, fu - radius), min(w, fu + radius + 1)
        y0, y1 = max(0, fv - radius), min(h, fv + radius + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        a = (np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2 * sigma * sigma)) * opacity).astype(np.float32)
        wa = a * (1.0 - alpha[y0:y1, x0:x1])
        alpha[y0:y1, x0:x1] += wa
        rows.append((yy * w + xx).ravel())
        cols.append(np.full(wa.size, i, np.int64))
        vals.append(wa.ravel())
        if 0 <= fu < w and 0 <= fv < h:
            own[i] = wa[fv - y0, fu - x0]
    if rows:
        return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals), alpha, uv, z, own
    e = np.zeros(0, np.int64)
    return e, e, np.zeros(0, np.float32), alpha, uv, z, own


def _ssim(x, y, valid):
    """Mean SSIM over valid pixels; x, y: (V,3,H,W), valid: (V,1,H,W) bool."""
    g = torch.exp(-(torch.arange(11, dtype=torch.float32) - 5) ** 2 / (2 * 1.5 ** 2))
    g = (g / g.sum())
    win = (g[:, None] * g[None, :])[None, None].repeat(3, 1, 1, 1)
    mu_x = Fnn.conv2d(x, win, padding=5, groups=3)
    mu_y = Fnn.conv2d(y, win, padding=5, groups=3)
    sxx = Fnn.conv2d(x * x, win, padding=5, groups=3) - mu_x ** 2
    syy = Fnn.conv2d(y * y, win, padding=5, groups=3) - mu_y ** 2
    sxy = Fnn.conv2d(x * y, win, padding=5, groups=3) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    m = valid.expand_as(s)
    return s[m].mean()


def map_visibility(mp, points):
    """Splat weights and per-view visibility of every Gaussian in every mapping view."""
    views = []
    for v in range(len(mp["names"])):
        views.append(splat_weights(points, mp["R"][v], mp["t"][v], mp["K"], mp["size"]))
    return views


def init_attributes(mp, points, views, vis_thr=0.15, seed=0):
    """Average of the mapping-view colour / feature at each Gaussian's projection."""
    n = len(points)
    D = mp["feature"].shape[-1]
    feats = np.zeros((n, D), np.float64)
    cols = np.zeros((n, 3), np.float64)
    cnt = np.zeros(n)
    for v, (_, _, _, _, uv, z, own) in enumerate(views):
        m = own >= vis_thr
        if not m.any():
            continue
        feats[m] += bilinear(mp["feature"][v], uv[m])
        cols[m] += bilinear(mp["image"][v].astype(np.float32) / 255.0, uv[m])
        cnt[m] += 1
    seen = cnt > 0
    feats[seen] /= cnt[seen, None]
    cols[seen] /= cnt[seen, None]
    rng = np.random.default_rng(seed)
    feats[~seen] = rng.normal(size=(int((~seen).sum()), D))
    cols[~seen] = 0.5
    return normalize(feats).astype(np.float32), cols.astype(np.float32)


def train_feature_gaussian(mp, points, views, steps=100, lr=0.01, seed=0):
    """Optimise colour + feature attributes through the renderer (Eq. 1-3, 10)."""
    f0, c0 = init_attributes(mp, points, views, seed=seed)
    if steps <= 0:
        return f0, c0
    V = len(views)
    h, w = mp["size"]
    P = h * w
    n, D = f0.shape
    rows = np.concatenate([vw[0] + v * P for v, vw in enumerate(views)])
    cols = np.concatenate([vw[1] for vw in views])
    vals = np.concatenate([vw[2] for vw in views])
    nz = vals > 1e-5  # drop fully occluded contributions
    rows, cols, vals = rows[nz], cols[nz], vals[nz]
    W = torch.sparse_coo_tensor(torch.from_numpy(np.stack([rows, cols])), torch.from_numpy(vals.astype(np.float32)),
                                (V * P, n)).coalesce()
    alpha = torch.from_numpy(np.stack([vw[3] for vw in views]).reshape(V * P))
    covered = alpha > 0.05
    Ft = torch.from_numpy(mp["feature"].reshape(V * P, D).astype(np.float32))
    fvalid = covered & (Ft.norm(dim=1) > 0.5)
    It = torch.from_numpy(mp["image"].astype(np.float32) / 255.0).permute(0, 3, 1, 2)  # V,3,H,W
    vmask = covered.reshape(V, 1, h, w)
    f = torch.tensor(f0, requires_grad=True)
    c = torch.tensor(c0, requires_grad=True)
    opt = torch.optim.Adam([f, c], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for step in range(steps):
        fr = torch.sparse.mm(W, Fnn.normalize(f, dim=1))
        fr = Fnn.normalize(fr, dim=1)
        loss_f = (fr - Ft).abs().mean(1)[fvalid].mean()
        cr = torch.sparse.mm(W, c) / alpha.clamp_min(1e-4)[:, None]
        cr = cr.reshape(V, h, w, 3).permute(0, 3, 1, 2)
        l1 = (cr - It).abs().mean(1, keepdim=True)[vmask].mean()
        loss_rgb = 0.8 * l1 + 0.2 * (1.0 - _ssim(cr, It, vmask)) / 2.0
        loss = loss_rgb + loss_f
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 50 == 0 or step == steps - 1:
            log(f"feature-gaussian step {step}: L_f={loss_f.item():.4f} L_rgb={loss_rgb.item():.4f}")
    return normalize(f.detach().numpy()).astype(np.float32), c.detach().numpy().astype(np.float32)


# --------------------------------------------------------------------------- Sec 3.2 MO sampling
def matching_scores(mp, feats, views, vis_thr=0.15, min_views=2):
    """Eq. 4: mean cosine between f_i and F_t(I)[u_i, v_i] over the views where g_i is visible."""
    n = len(feats)
    s = np.zeros(n)
    cnt = np.zeros(n)
    for v, (_, _, _, _, uv, z, own) in enumerate(views):
        m = own >= vis_thr
        if not m.any():
            continue
        s[m] += (normalize(bilinear(mp["feature"][v], uv[m])) * feats[m]).sum(1)
        cnt[m] += 1
    score = np.full(n, -np.inf)
    ok = cnt >= min_views
    score[ok] = s[ok] / cnt[ok]
    return score, cnt


def matching_oriented_sampling(points, score, anchors=384, k=32, seed=3, mode="mo"):
    rng = np.random.default_rng(seed)
    cand = np.where(np.isfinite(score))[0]
    anchor_idx = rng.choice(len(points), min(anchors, len(points)), replace=False)
    if mode == "random":
        pick = anchor_idx[np.isfinite(score[anchor_idx])]
        return np.unique(pick)
    selected = []
    for ai in anchor_idx:
        d = np.sum((points - points[ai]) ** 2, axis=1)
        nn_idx = np.argpartition(d, min(k, len(points) - 1))[:k]
        best = nn_idx[np.argmax(score[nn_idx])]
        if np.isfinite(score[best]):
            selected.append(best)
    if not selected:
        return cand[:1]
    return np.unique(np.array(selected, np.int64))


# --------------------------------------------------------------------------- Sec 3.3 detector
class Detector(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 1, 1),
        )

    def forward(self, x):
        return self.net(x)


def train_detector(mp, landmarks, views, steps=1500, lr=1e-3, seed=11, vis_thr=0.15):
    torch.manual_seed(seed)
    h, w = mp["size"]
    D = mp["feature"].shape[-1]
    model = Detector(D)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
    data = []
    for v, (_, _, _, _, uv, z, own) in enumerate(views):
        feat = torch.from_numpy(mp["feature"][v]).permute(2, 0, 1)[None].float()
        target = torch.zeros((1, 1, h, w))
        sel = landmarks[own[landmarks] >= vis_thr]
        for u, vv in uv[sel]:
            x = int(np.clip(round(u), 0, w - 1))
            y = int(np.clip(round(vv), 0, h - 1))
            target[0, 0, y, x] = 1.0
        target = Fnn.max_pool2d(target, 5, 1, 2)
        data.append((feat, target))
    pos_weight = torch.tensor(6.0)
    for step in range(steps):
        feat, target = data[step % len(data)]
        loss = Fnn.binary_cross_entropy_with_logits(model(feat), target, pos_weight=pos_weight)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == steps - 1:
            log(f"detector step {step}: bce={loss.item():.4f}")
    model.eval()
    return model


def detect(model, qf, n=256, radius=4):
    with torch.no_grad():
        heat = torch.sigmoid(model(torch.from_numpy(qf).permute(2, 0, 1)[None].float()))[0, 0].numpy()
    heat = heat * (np.linalg.norm(qf, axis=-1) > 0.5)
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    pooled = cv2.dilate(heat.astype(np.float32), kernel)
    ys, xs = np.where((heat >= pooled) & (heat > 1e-6))
    order = np.argsort(-heat[ys, xs], kind="stable")[:n]
    return np.stack([xs[order], ys[order]], 1).astype(np.float32)


# --------------------------------------------------------------------------- Sec 3.4 localization
def pnp_ransac(xyz, uv, K, reproj, iters, min_inliers, seed):
    if len(xyz) < max(6, min_inliers):
        return None
    cv2.setRNGSeed(int(seed) % 2147483647)
    ok, rvec, tvec, inl = cv2.solvePnPRansac(
        xyz.astype(np.float64), uv.astype(np.float64), K, None, iterationsCount=iters,
        reprojectionError=reproj, confidence=0.9999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < min_inliers:
        return None
    inl = inl.reshape(-1)
    rvec, tvec = cv2.solvePnPRefineLM(xyz[inl].astype(np.float64), uv[inl].astype(np.float64), K, None, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(tvec))):
        return None
    return R, tvec.reshape(3), len(inl)


def sparse_stage(qf, model, lm_xyz, lm_feat, K, n_kpts=256, seed=0, match="nn"):
    kpts = detect(model, qf, n=n_kpts)
    if len(kpts) < 6:
        return None
    desc = normalize(bilinear(qf, kpts))
    sim = desc @ lm_feat.T
    j = np.argmax(sim, axis=1)  # nearest landmark for every keypoint (paper)
    qi = np.arange(len(j))
    if match == "mutual":
        keep = np.argmax(sim, axis=0)[j] == qi
        if keep.sum() >= 8:
            qi, j = qi[keep], j[keep]
    return pnp_ransac(lm_xyz[j], kpts[qi], K, reproj=3.0, iters=2000, min_inliers=8, seed=seed)


def _softmax(x, axis):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def dual_softmax_mnn(A, B, tau):
    S = (A @ B.T) / tau
    P = _softmax(S, 1) * _softmax(S, 0)
    j = P.argmax(1)
    i_rev = P.argmax(0)
    mutual = i_rev[j] == np.arange(len(j))
    return np.where(mutual)[0], j[mutual]


def _pool(f, c):
    h, w = f.shape[:2]
    hc, wc = h // c, w // c
    return f[: hc * c, : wc * c].reshape(hc, c, wc, c, *f.shape[2:]).mean(axis=(1, 3))


def dense_stage(R, t, qf, gmap, K, size, iters=4, cell=8, margin=2, tau=0.1, subpixel=False, seed=0):
    """Coarse-to-fine dense alignment of the query feature map to the rendered feature field."""
    h, w = size
    D = qf.shape[-1]
    wc = w // cell
    qnorm = np.linalg.norm(qf, axis=-1)
    qc = normalize(_pool(qf, cell)).reshape(-1, D)
    qc_ok = np.where(_pool((qnorm > 0.5).astype(np.float32), cell).reshape(-1) > 0.5)[0]
    R_cur, t_cur, ninl = R, t, 0
    for it in range(iters):
        _, rf, depth, alpha = render_points(gmap["points"], gmap["colors"], gmap["feats"], R_cur, t_cur, K, size)
        rc = normalize(_pool(rf, cell)).reshape(-1, D)
        rc_ok = np.where(_pool(alpha, cell).reshape(-1) > 0.3)[0]
        if len(rc_ok) < 8 or len(qc_ok) < 8:
            break
        ci, cj = dual_softmax_mnn(rc[rc_ok], qc[qc_ok], tau)
        ci, cj = rc_ok[ci], qc_ok[cj]
        pr_all, pq_all = [], []
        for a, b in zip(ci, cj):
            ay, ax = divmod(int(a), wc)
            by, bx = divmod(int(b), wc)
            ys_r, xs_r = np.mgrid[ay * cell:(ay + 1) * cell, ax * cell:(ax + 1) * cell]
            qy0, qy1 = max(0, by * cell - margin), min(h, (by + 1) * cell + margin)
            qx0, qx1 = max(0, bx * cell - margin), min(w, (bx + 1) * cell + margin)
            ys_q, xs_q = np.mgrid[qy0:qy1, qx0:qx1]
            fr_r = rf[ys_r, xs_r].reshape(-1, D)
            fr_q = qf[ys_q, xs_q].reshape(-1, D)
            fi, fj = dual_softmax_mnn(fr_r, fr_q, tau)
            keep = (alpha[ys_r, xs_r].reshape(-1)[fi] > 0.3) & (qnorm[ys_q, xs_q].reshape(-1)[fj] > 0.5)
            fi, fj = fi[keep], fj[keep]
            if len(fi) == 0:
                continue
            pr = np.stack([xs_r.reshape(-1)[fi], ys_r.reshape(-1)[fi]], 1).astype(np.float64)
            pq = np.stack([xs_q.reshape(-1)[fj], ys_q.reshape(-1)[fj]], 1).astype(np.float64)
            if subpixel:
                offs = np.array([(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], np.float64)
                cand = pq[:, None, :] + offs[None]
                cx = np.clip(cand[..., 0], 0, w - 1).astype(int)
                cy = np.clip(cand[..., 1], 0, h - 1).astype(int)
                sims = np.einsum("nd,nkd->nk", fr_r[fi], qf[cy, cx])
                wgt = _softmax(sims / 0.05, 1)
                pq = pq + (wgt[..., None] * offs[None]).sum(1)
            pr_all.append(pr)
            pq_all.append(pq)
        if not pr_all:
            break
        pr = np.concatenate(pr_all)
        pq = np.concatenate(pq_all)
        z = depth[pr[:, 1].astype(int), pr[:, 0].astype(int)].astype(np.float64)
        good = z > 1e-3
        pr, pq, z = pr[good], pq[good], z[good]
        xyz_cam = np.stack([(pr[:, 0] - K[0, 2]) * z / K[0, 0], (pr[:, 1] - K[1, 2]) * z / K[1, 1], z], 1)
        xyz = (R_cur.T @ (xyz_cam - t_cur).T).T
        sol = pnp_ransac(xyz, pq, K, reproj=2.0, iters=500, min_inliers=12, seed=seed + 1000 * (it + 1))
        if sol is None:
            break
        R_cur, t_cur, ninl = sol
    return R_cur, t_cur, ninl


# --------------------------------------------------------------------------- driver
def train(data_dir, ckpt, seed=0, fg_steps=100, det_steps=1500, anchors=384, k=32, landmark_mode="mo"):
    ckpt = Path(ckpt)
    ckpt.mkdir(parents=True, exist_ok=True)
    mp = load_mapping(data_dir)
    points = mp["points"]
    log(f"mapping: {len(mp['names'])} views, {len(points)} SfM points")
    views = map_visibility(mp, points)
    feats, colors = train_feature_gaussian(mp, points, views, steps=fg_steps, seed=seed)
    score, cnt = matching_scores(mp, feats, views)
    landmarks = matching_oriented_sampling(points, score, anchors=anchors, k=k, seed=3 + seed, mode=landmark_mode)
    log(f"landmarks: {len(landmarks)} (mode={landmark_mode})")
    model = train_detector(mp, landmarks, views, steps=det_steps, seed=11 + seed)
    np.savez_compressed(ckpt / "stdloc_map.npz", points=points, colors=colors, feats=feats, landmarks=landmarks,
                        score=score)
    torch.save(model.state_dict(), ckpt / "stdloc_detector.pt")
    (ckpt / "stdloc_train_config.json").write_text(json.dumps(dict(
        seed=seed, fg_steps=fg_steps, det_steps=det_steps, anchors=anchors, k=k, landmark_mode=landmark_mode)))


def load_trained(ckpt, dim):
    z = np.load(Path(ckpt) / "stdloc_map.npz")
    gmap = {"points": z["points"], "colors": z["colors"], "feats": z["feats"]}
    model = Detector(dim)
    model.load_state_dict(torch.load(Path(ckpt) / "stdloc_detector.pt", map_location="cpu"))
    model.eval()
    return gmap, z["landmarks"], model


def localize(data_dir, ckpt, variant="stdloc", dense=True, dense_iters=4, subpixel=False, n_kpts=256, match="nn"):
    ckpt = Path(ckpt)
    results = []
    for split in ("dev", "test"):
        q = load_queries(data_dir, split)
        K, size = q["K"], q["size"]
        gmap, landmarks, model = load_trained(ckpt, q["feature"].shape[-1])
        lm_xyz = gmap["points"][landmarks].astype(np.float64)
        lm_feat = gmap["feats"][landmarks]
        for qi, qid in enumerate(q["ids"]):
            qf = q["feature"][qi]
            seed = int(qid[1:9], 16) % (2 ** 31)
            sol = sparse_stage(qf, model, lm_xyz, lm_feat, K, n_kpts=n_kpts, seed=seed, match=match)
            R = t = None
            if sol is not None:
                R, t, _ = sol
                if dense:
                    R, t, _ = dense_stage(R, t, qf, gmap, K, size, iters=dense_iters, subpixel=subpixel, seed=seed)
            results.append({"name": qid, "R": None if R is None else np.asarray(R).tolist(),
                            "t": None if t is None else np.asarray(t).reshape(3).tolist()})
        log(f"localized {len(q['ids'])} {split} queries")
    (ckpt / f"{variant}_predictions.json").write_text(json.dumps({"variant": variant, "results": results}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "localize", "run"])
    ap.add_argument("--data", default="/home/user/data/synthetic_stdloc")
    ap.add_argument("--ckpt", default="/home/user/checkpoints/stdloc_synth")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fg-steps", type=int, default=100)
    ap.add_argument("--det-steps", type=int, default=1500)
    ap.add_argument("--anchors", type=int, default=384)
    ap.add_argument("--landmarks", choices=["mo", "random"], default="mo")
    ap.add_argument("--variant", default="stdloc")
    ap.add_argument("--no-dense", action="store_true")
    ap.add_argument("--dense-iters", type=int, default=4)
    ap.add_argument("--subpixel", action="store_true")
    ap.add_argument("--keypoints", type=int, default=256)
    ap.add_argument("--match", choices=["nn", "mutual"], default="nn")
    a = ap.parse_args()
    if a.cmd in ("train", "run"):
        train(a.data, a.ckpt, seed=a.seed, fg_steps=a.fg_steps, det_steps=a.det_steps, anchors=a.anchors,
              landmark_mode=a.landmarks)
    if a.cmd in ("localize", "run"):
        localize(a.data, a.ckpt, variant=a.variant, dense=not a.no_dense, dense_iters=a.dense_iters,
                 subpixel=a.subpixel, n_kpts=a.keypoints, match=a.match)


if __name__ == "__main__":
    main()
