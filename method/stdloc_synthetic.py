import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from data.synthetic_scene import project, render_points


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


def load_frames(data_dir, split):
    m = json.loads((Path(data_dir) / "manifest.json").read_text())
    return [f["name"] for f in m["frames"] if f["split"] == split]


def bilinear(fmap, uv):
    h, w = fmap.shape[:2]
    x = np.clip(uv[:, 0], 0, w - 1)
    y = np.clip(uv[:, 1], 0, h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.clip(x0 + 1, 0, w - 1), np.clip(y0 + 1, 0, h - 1)
    wx, wy = x - x0, y - y0
    return ((1 - wx) * (1 - wy))[:, None] * fmap[y0, x0] + (wx * (1 - wy))[:, None] * fmap[y0, x1] + ((1 - wx) * wy)[:, None] * fmap[y1, x0] + (wx * wy)[:, None] * fmap[y1, x1]


def matching_oriented_sampling(data_dir, anchors=192, k=24, mode="mo"):
    d = Path(data_dir)
    scene = np.load(d / "scene.npz")
    pts, feats, K, size = scene["points"], scene["features"], scene["K"], tuple(scene["size"])
    scores = np.zeros(len(pts), np.float32)
    counts = np.zeros(len(pts), np.float32)
    for name in load_frames(data_dir, "train"):
        fr = np.load(d / f"{name}.npz")
        uv, z = project(pts, fr["R"], fr["t"], K)
        h, w = size
        mask = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        sampled = bilinear(fr["feature"], uv[mask])
        scores[mask] += (sampled * feats[mask]).sum(1)
        counts[mask] += 1
    scores /= np.maximum(counts, 1)
    visibility = counts / max(len(load_frames(data_dir, "train")), 1)
    scores = scores + 0.25 * visibility
    scores[counts < 2] = -1.0
    rng = np.random.default_rng(3)
    anchor_idx = rng.choice(len(pts), anchors, replace=False)
    if mode == "random":
        return anchor_idx
    selected = []
    for ai in anchor_idx:
        dist = np.sum((pts - pts[ai]) ** 2, axis=1)
        nn = np.argpartition(dist, k)[:k]
        selected.append(nn[np.argmax(scores[nn])])
    return np.unique(np.array(selected, np.int64))


def train_feature_gaussian(data_dir, out_path):
    """Distill per-Gaussian RGB and feature attributes from posed training views."""
    d = Path(data_dir)
    scene = np.load(d / "scene.npz")
    pts, K, size = scene["points"], scene["K"], tuple(scene["size"])
    dim = scene["features"].shape[1]
    colors = np.zeros((len(pts), 3), np.float32)
    feats = np.zeros((len(pts), dim), np.float32)
    counts = np.zeros((len(pts), 1), np.float32)
    for name in load_frames(data_dir, "train"):
        fr = np.load(d / f"{name}.npz")
        uv, z = project(pts, fr["R"], fr["t"], K)
        h, w = size
        mask = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        colors[mask] += bilinear(fr["image"], uv[mask])
        feats[mask] += bilinear(fr["feature"], uv[mask])
        counts[mask] += 1
    colors /= np.maximum(counts, 1)
    feats /= np.maximum(counts, 1)
    feats /= np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-6)
    missing = counts[:, 0] == 0
    colors[missing] = scene["colors"][missing]
    feats[missing] = scene["features"][missing]
    np.savez_compressed(out_path, points=pts, colors=colors, features=feats, K=K, size=np.array(size))
    return pts, colors, feats, K, size


def train_detector(data_dir, landmarks, out_path, steps=360):
    torch.manual_seed(11)
    np.random.seed(11)
    d = Path(data_dir)
    scene = np.load(d / "scene.npz")
    pts, K, size = scene["points"], scene["K"], tuple(scene["size"])
    dim = scene["features"].shape[1]
    model = Detector(dim)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    frames = load_frames(data_dir, "train")
    for step in range(steps):
        fr = np.load(d / f"{frames[step % len(frames)]}.npz")
        feat = torch.from_numpy(fr["feature"]).permute(2, 0, 1)[None].float()
        target = torch.zeros((1, 1, int(size[0]), int(size[1])))
        uv, z = project(pts[landmarks], fr["R"], fr["t"], K)
        ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < size[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < size[0])
        for u, v in uv[ok]:
            # Coordinates are filtered before rounding, but a point at 127.6 in a
            # 128-wide image rounds to 128. Clamp after rounding for the target map.
            x = int(np.clip(round(u), 0, int(size[1]) - 1))
            y = int(np.clip(round(v), 0, int(size[0]) - 1))
            target[0, 0, y, x] = 1.0
        target = torch.nn.functional.max_pool2d(target, 5, 1, 2)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(feat), target, pos_weight=torch.tensor(6.0))
        opt.zero_grad(); loss.backward(); opt.step()
    torch.save(model.state_dict(), out_path)


def nms_points(heat, n=180, radius=4):
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    pooled = cv2.dilate(heat.astype(np.float32), kernel)
    ys, xs = np.where((heat == pooled) & (heat > np.quantile(heat, 0.75)))
    vals = heat[ys, xs]
    order = np.argsort(-vals)[:n]
    return np.stack([xs[order], ys[order]], axis=1).astype(np.float32)


def filter_matches(qfeat, lfeat, min_matches=8):
    sim = qfeat @ lfeat.T
    best = np.argmax(sim, axis=1)
    best_score = sim[np.arange(len(qfeat)), best]
    if lfeat.shape[0] > 1:
        second = np.partition(sim, -2, axis=1)[:, -2]
    else:
        second = np.full_like(best_score, -1.0)
    reverse = np.argmax(sim, axis=0)
    mutual = reverse[best] == np.arange(len(qfeat))
    margin = best_score - second
    keep = mutual & (best_score > 0.35) & (margin > 0.015)
    if int(keep.sum()) < min_matches:
        order = np.argsort(-(best_score + margin))[: max(min_matches, 16)]
        keep = np.zeros(len(qfeat), dtype=bool)
        keep[order] = True
    return np.where(keep)[0], best[keep]


def solve_pose(kpts, qfeat, xyz, lfeat, K):
    qi, li = filter_matches(qfeat, lfeat)
    if len(qi) < 4:
        return None, None, 0
    ok, rvec, t, inliers = cv2.solvePnPRansac(xyz[li].astype(np.float32), kpts[qi].astype(np.float32), K, None, iterationsCount=500, reprojectionError=4.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return None, None, 0
    R, _ = cv2.Rodrigues(rvec)
    return R.astype(np.float32), t.reshape(3).astype(np.float32), 0 if inliers is None else len(inliers)


def dense_refine(R, t, frame, points, colors, feats, K, size):
    _, rf, depth, alpha = render_points(points, colors, feats, R, t, K, size)
    qf = frame["feature"]
    h, w = int(size[0]), int(size[1])
    step = 6
    ys, xs = np.where(alpha[::step, ::step] > 0.3)
    if len(xs) < 8:
        return R, t, 0
    p_render = np.stack([xs * step, ys * step], 1).astype(np.float32)
    a = rf[p_render[:, 1].astype(int), p_render[:, 0].astype(int)]
    b = qf[::step, ::step].reshape(-1, qf.shape[-1])
    grid = np.stack(np.meshgrid(np.arange(0, w, step), np.arange(0, h, step)), -1).reshape(-1, 2).astype(np.float32)
    sim = a @ b.T
    j = np.argmax(sim, axis=1)
    reverse = np.argmax(sim, axis=0)
    conf = sim[np.arange(len(j)), j]
    mutual = reverse[j] == np.arange(len(j))
    keep = mutual & (conf > np.quantile(conf, 0.65))
    if int(keep.sum()) < 8:
        keep = conf > np.quantile(conf, 0.8)
    p_render = p_render[keep]
    p_query = grid[j[keep]]
    z = depth[p_render[:, 1].astype(int), p_render[:, 0].astype(int)]
    x = (p_render[:, 0] - K[0, 2]) * z / K[0, 0]
    y = (p_render[:, 1] - K[1, 2]) * z / K[1, 1]
    xyz_cam = np.stack([x, y, z], 1)
    xyz_world = (R.T @ (xyz_cam - t).T).T
    ok, rvec, tv, inl = cv2.solvePnPRansac(xyz_world.astype(np.float32), p_query.astype(np.float32), K, None, iterationsCount=200, reprojectionError=5.0, flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return R, t, 0
    R2, _ = cv2.Rodrigues(rvec)
    return R2.astype(np.float32), tv.reshape(3).astype(np.float32), 0 if inl is None else len(inl)


def pose_delta(R0, t0, R1, t1):
    d = R1 @ R0.T
    c = np.clip((np.trace(d) - 1.0) / 2.0, -1.0, 1.0)
    drot = float(np.degrees(np.arccos(c)))
    dtrans = float(np.linalg.norm(t1 - t0))
    return drot, dtrans


def run(data_dir, out_dir, variant="stdloc"):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    fg_path = out / f"{variant}_feature_gaussian.npz"
    pts, colors, feats, K, size = train_feature_gaussian(data_dir, fg_path)
    uses_scene_detector = variant in {"stdloc", "stdloc_sparse"}
    uses_dense_refine = variant == "stdloc"
    if uses_scene_detector:
        landmarks = matching_oriented_sampling(data_dir, anchors=384, k=32, mode="mo")
    else:
        landmarks = matching_oriented_sampling(data_dir, anchors=192, k=24, mode="random")
    if uses_scene_detector:
        det_path = out / f"{variant}_detector.pt"
        train_detector(data_dir, landmarks, det_path)
        model = Detector(feats.shape[1]); model.load_state_dict(torch.load(det_path, map_location="cpu")); model.eval()
    results = []
    sparse_stage_results = []
    for name in load_frames(data_dir, "test"):
        fr = np.load(Path(data_dir) / f"{name}.npz")
        if uses_scene_detector:
            with torch.no_grad():
                detector_heat = torch.sigmoid(model(torch.from_numpy(fr["feature"]).permute(2, 0, 1)[None].float()))[0, 0].numpy()
            saliency = np.linalg.norm(fr["feature"], axis=-1) * fr["alpha"]
            saliency /= max(float(saliency.max()), 1e-6)
            heat = 0.7 * detector_heat + 0.3 * saliency
            kpts = nms_points(heat, n=220)
        else:
            kpts = nms_points(np.linalg.norm(fr["feature"], axis=-1) * fr["alpha"])
        qfeat = bilinear(fr["feature"], kpts)
        qfeat /= np.maximum(np.linalg.norm(qfeat, axis=1, keepdims=True), 1e-6)
        R, t, ninl = solve_pose(kpts, qfeat, pts[landmarks], feats[landmarks], K)
        dinl = 0
        sparse_stage_results.append({"name": name, "R": None if R is None else R.tolist(), "t": None if t is None else t.tolist(), "sparse_inliers": ninl, "dense_inliers": 0})
        if R is not None and uses_dense_refine:
            R2, t2, dinl = dense_refine(R, t, fr, pts, colors, feats, K, size)
            drot, dtrans = pose_delta(R, t, R2, t2)
            if dinl >= max(12, ninl) and drot < 5.0 and dtrans < 0.35:
                R, t = R2, t2
        results.append({"name": name, "R": None if R is None else R.tolist(), "t": None if t is None else t.tolist(), "sparse_inliers": ninl, "dense_inliers": dinl})
    if variant == "stdloc":
        (out / "stdloc_sparse_predictions.json").write_text(json.dumps({"variant": "stdloc_sparse", "results": sparse_stage_results}, indent=2))
    (out / f"{variant}_predictions.json").write_text(json.dumps({"variant": variant, "results": results}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/data/synthetic_stdloc")
    ap.add_argument("--out", default="/home/user/checkpoints/stdloc_synth")
    ap.add_argument("--variant", choices=["stdloc", "stdloc_sparse", "baseline"], default="stdloc")
    args = ap.parse_args()
    run(args.data, args.out, args.variant)
