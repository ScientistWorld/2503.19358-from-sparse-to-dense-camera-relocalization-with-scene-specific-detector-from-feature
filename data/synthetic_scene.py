import json
import math
from pathlib import Path

import numpy as np


def look_at(camera_center, target=(0.0, 0.0, 4.5)):
    c = np.asarray(camera_center, np.float32)
    t = np.asarray(target, np.float32)
    z = t - c
    z /= np.linalg.norm(z)
    x = np.cross(z, np.array([0.0, 1.0, 0.0], np.float32))
    x /= np.linalg.norm(x)
    # Use a proper right-handed camera frame. The opposite cross-product order
    # creates a reflection matrix, which OpenCV PnP cannot reproduce.
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=0)


def project(points, R, t, K):
    pc = (R @ points.T).T + t[None]
    uv = (K @ pc.T).T
    uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6)
    return uv, pc[:, 2]


def render_points(points, colors, feats, R, t, K, size, sigma=1.4):
    h, w = int(size[0]), int(size[1])
    uv, z = project(points, R, t, K)
    img = np.zeros((h, w, 3), np.float32)
    fmap = np.zeros((h, w, feats.shape[1]), np.float32)
    depth = np.zeros((h, w), np.float32)
    alpha = np.zeros((h, w), np.float32)
    order = np.argsort(-z)
    radius = int(math.ceil(3 * sigma))
    for i in order:
        if z[i] <= 0:
            continue
        u, v = uv[i]
        if u < -radius or v < -radius or u >= w + radius or v >= h + radius:
            continue
        x0, x1 = max(0, int(u) - radius), min(w, int(u) + radius + 1)
        y0, y1 = max(0, int(v) - radius), min(h, int(v) + radius + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        a = np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2 * sigma * sigma)).astype(np.float32) * 0.75
        trans = 1.0 - alpha[y0:y1, x0:x1]
        wa = a * trans
        img[y0:y1, x0:x1] += wa[..., None] * colors[i]
        fmap[y0:y1, x0:x1] += wa[..., None] * feats[i]
        depth[y0:y1, x0:x1] += wa * z[i]
        alpha[y0:y1, x0:x1] += wa
    valid = alpha > 1e-4
    img[valid] /= alpha[valid, None]
    fmap[valid] /= alpha[valid, None]
    depth[valid] /= alpha[valid]
    fmap /= np.maximum(np.linalg.norm(fmap, axis=-1, keepdims=True), 1e-6)
    return img, fmap, depth, alpha


def make_dataset(out_dir, seed=7, n_points=900, n_train=28, n_test=40, size=(96, 128), dim=32):
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    xs = rng.uniform(-2.2, 2.2, n_points)
    ys = rng.uniform(-1.3, 1.3, n_points)
    zs = rng.uniform(3.0, 6.2, n_points)
    points = np.stack([xs, ys, zs], axis=1).astype(np.float32)
    colors = np.stack([(xs + 2.2) / 4.4, (ys + 1.3) / 2.6, (zs - 3.0) / 3.2], axis=1).astype(np.float32)
    W = rng.normal(size=(3, dim)).astype(np.float32)
    coord_code = points @ W
    coord_code /= np.maximum(np.linalg.norm(coord_code, axis=1, keepdims=True), 1e-6)
    feats = rng.normal(size=(n_points, dim)).astype(np.float32)
    feats += 0.2 * coord_code
    feats /= np.linalg.norm(feats, axis=1, keepdims=True)
    h, w = size
    K = np.array([[92.0, 0, w / 2], [0, 92.0, h / 2], [0, 0, 1]], np.float32)
    frames = []
    total = n_train + n_test
    train_idx = set(np.round(np.linspace(0, total - 1, n_train)).astype(int).tolist())
    for j in range(total):
        ang = 2 * np.pi * j / total
        rad = 1.0 + 0.25 * np.sin(3 * ang)
        c = np.array([rad * np.cos(ang), 0.45 * np.sin(2 * ang), 1.0 + rad * np.sin(ang)], np.float32)
        R = look_at(c)
        t = -R @ c
        img, fmap, depth, alpha = render_points(points, colors, feats, R, t, K, size)
        split = "train" if j in train_idx else "test"
        name = f"{split}_{j:03d}"
        np.savez_compressed(out / f"{name}.npz", image=img, feature=fmap, depth=depth, alpha=alpha, R=R, t=t, K=K)
        frames.append({"name": name, "split": split})
    np.savez_compressed(out / "scene.npz", points=points, colors=colors, features=feats, K=K, size=np.array(size))
    (out / "manifest.json").write_text(json.dumps({"frames": frames, "seed": seed, "n_points": n_points}, indent=2))


if __name__ == "__main__":
    make_dataset("/home/user/data/synthetic_stdloc")
