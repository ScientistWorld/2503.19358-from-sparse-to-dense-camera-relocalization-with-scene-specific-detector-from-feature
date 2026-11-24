"""Maintainer-only builder of the synthetic relocalization benchmark.

Lives in eval/test/ because it holds the secret world and query seeds: anything
that can regenerate the hidden test poses must stay here.  It writes

  <data_dir>/mapping.npz          posed mapping views + SfM-style point cloud (public)
  <data_dir>/queries_dev.npz      development query inputs (public)
  <data_dir>/dev_labels.json      development query poses (public)
  <data_dir>/queries_test.npz     hidden-test query inputs, no poses (public)
  <labels_out>                    hidden-test query poses (eval/test/test_labels.json)

The world is a cloud of screen-space Gaussian splats with random 32-d
descriptors.  The public point cloud is a corrupted copy (missing points,
position noise, floaters), as an SfM reconstruction would be.  Queries are
off-trajectory views with sensor noise, an appearance change in descriptor
space and occluding objects; dev and test queries share one distribution.

Run:  python -m eval.test.build_benchmark  (writes the files in place)
      python -m eval.test.build_benchmark --config B --data tmp/x --labels tmp/x/test_labels.json
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- secrets
WORLD_SEED = 50_731_177
SFM_SEED = 91_224_603
DEV_SEED = 27_182_818
TEST_SEED = 16_180_339
SPLIT_SALT = {"dev": "d7f1", "test": "c39a"}

CONFIGS = {
    # moderate nuisance
    "A": dict(n_points=1500, n_map=28, n_dev=40, n_test=60,
              sfm_keep=0.9, sfm_noise=0.01, floater_frac=0.06,
              noise_lo=0.02, noise_hi=0.08, illum_hi=0.25, occ_max=2, occ_lo=6, occ_hi=20,
              rad_jit=0.25, h_jit=0.15, tgt_jit=0.4, roll_deg=6.0),
    # strong nuisance
    "B": dict(n_points=1500, n_map=28, n_dev=40, n_test=60,
              sfm_keep=0.9, sfm_noise=0.01, floater_frac=0.06,
              noise_lo=0.04, noise_hi=0.14, illum_hi=0.40, occ_max=3, occ_lo=8, occ_hi=26,
              rad_jit=0.30, h_jit=0.20, tgt_jit=0.5, roll_deg=8.0),
    # denser world, moderate nuisance
    "C": dict(n_points=2400, n_map=28, n_dev=40, n_test=60,
              sfm_keep=0.9, sfm_noise=0.01, floater_frac=0.06,
              noise_lo=0.02, noise_hi=0.08, illum_hi=0.25, occ_max=2, occ_lo=6, occ_hi=20,
              rad_jit=0.25, h_jit=0.15, tgt_jit=0.4, roll_deg=6.0),
    # sparser mapping, noisier reconstruction, harder queries
    "H1": dict(n_points=1500, n_map=16, n_dev=40, n_test=60,
               sfm_keep=0.85, sfm_noise=0.015, floater_frac=0.12,
               noise_lo=0.03, noise_hi=0.12, illum_hi=0.35, occ_max=3, occ_lo=8, occ_hi=30,
               rad_jit=0.4, h_jit=0.25, tgt_jit=0.5, roll_deg=8.0),
    "H2": dict(n_points=1500, n_map=12, n_dev=40, n_test=60,
               sfm_keep=0.8, sfm_noise=0.02, floater_frac=0.15,
               noise_lo=0.04, noise_hi=0.16, illum_hi=0.45, occ_max=4, occ_lo=10, occ_hi=36,
               rad_jit=0.5, h_jit=0.3, tgt_jit=0.6, roll_deg=10.0),
    "H3": dict(n_points=1500, n_map=10, n_dev=40, n_test=60,
               sfm_keep=0.8, sfm_noise=0.03, floater_frac=0.2,
               noise_lo=0.05, noise_hi=0.2, illum_hi=0.5, occ_max=4, occ_lo=12, occ_hi=40,
               rad_jit=0.6, h_jit=0.35, tgt_jit=0.7, roll_deg=12.0),
    # scaled-up scene: many more (mostly occluded / blended) Gaussians
    "D1": dict(n_points=6000, n_map=20, n_dev=50, n_test=100,
               sfm_keep=0.9, sfm_noise=0.008, floater_frac=0.08,
               noise_lo=0.03, noise_hi=0.12, illum_hi=0.35, occ_max=3, occ_lo=8, occ_hi=30,
               rad_jit=0.4, h_jit=0.25, tgt_jit=0.5, roll_deg=8.0),
    "D2": dict(n_points=4000, n_map=20, n_dev=50, n_test=100,
               sfm_keep=0.9, sfm_noise=0.008, floater_frac=0.08,
               noise_lo=0.03, noise_hi=0.12, illum_hi=0.35, occ_max=3, occ_lo=8, occ_hi=30,
               rad_jit=0.4, h_jit=0.25, tgt_jit=0.5, roll_deg=8.0),
    "D3": dict(n_points=9000, n_map=20, n_dev=50, n_test=100,
               sfm_keep=0.9, sfm_noise=0.008, floater_frac=0.08,
               noise_lo=0.03, noise_hi=0.12, illum_hi=0.35, occ_max=3, occ_lo=8, occ_hi=30,
               rad_jit=0.4, h_jit=0.25, tgt_jit=0.5, roll_deg=8.0),
}
FINAL_CONFIG = "D1"

SIZE = (96, 128)
DIM = 32
FOCAL = 92.0
FEATURE_SCALE = 127.0
SIGMA = 1.4
OPACITY = 0.75
BOX_LO = np.array([-2.2, -1.3, 3.0])
BOX_HI = np.array([2.2, 1.3, 6.2])
TARGET = np.array([0.0, 0.0, 4.5])


# --------------------------------------------------------------------------- geometry / renderer (own copy)
def _look_at(c, target):
    z = target - c
    z = z / np.linalg.norm(z)
    x = np.cross(z, np.array([0.0, 1.0, 0.0]))
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=0)


def _project(points, R, t, K):
    pc = (R @ points.T).T + t[None]
    uv = (K @ pc.T).T
    uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6)
    return uv, pc[:, 2]


def _render(points, colors, feats, R, t, K, size):
    h, w = size
    uv, z = _project(points, R, t, K)
    feats = np.asarray(feats, np.float32)
    colors = np.asarray(colors, np.float32)
    img = np.zeros((h, w, 3), np.float32)
    fmap = np.zeros((h, w, feats.shape[1]), np.float32)
    depth = np.zeros((h, w), np.float32)
    alpha = np.zeros((h, w), np.float32)
    radius = int(math.ceil(3 * SIGMA))
    for i in np.argsort(z, kind="stable"):
        if z[i] <= 1e-3:
            continue
        u, v = uv[i]
        if u < -radius or v < -radius or u >= w + radius or v >= h + radius:
            continue
        x0, x1 = max(0, int(math.floor(u)) - radius), min(w, int(math.floor(u)) + radius + 1)
        y0, y1 = max(0, int(math.floor(v)) - radius), min(h, int(math.floor(v)) + radius + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        a = (np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2 * SIGMA * SIGMA)) * OPACITY).astype(np.float32)
        wa = a * (1.0 - alpha[y0:y1, x0:x1])
        img[y0:y1, x0:x1] += wa[..., None] * colors[i]
        fmap[y0:y1, x0:x1] += wa[..., None] * feats[i]
        depth[y0:y1, x0:x1] += wa * np.float32(z[i])
        alpha[y0:y1, x0:x1] += wa
    valid = alpha > 1e-4
    img[valid] /= alpha[valid, None]
    depth[valid] /= alpha[valid]
    fmap /= np.maximum(np.linalg.norm(fmap, axis=-1, keepdims=True), 1e-6)
    return img, fmap, depth, alpha


def _normalize(f):
    return f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-6)


def _quantize(f):
    return np.clip(np.round(f * FEATURE_SCALE), -127, 127).astype(np.int8)


def _to_u8(img):
    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- world
def make_world(cfg):
    rng = np.random.default_rng(WORLD_SEED)
    n = cfg["n_points"]
    pts = rng.uniform(BOX_LO, BOX_HI, size=(n, 3))
    colors = (pts - BOX_LO) / (BOX_HI - BOX_LO)
    W = rng.normal(size=(3, DIM))
    code = _normalize(pts @ W)
    feats = _normalize(rng.normal(size=(n, DIM)) + 0.2 * code)
    return pts.astype(np.float32), colors.astype(np.float32), feats.astype(np.float32)


def make_sfm(pts, cfg):
    rng = np.random.default_rng(SFM_SEED)
    keep = rng.random(len(pts)) < cfg["sfm_keep"]
    kept = pts[keep] + rng.normal(scale=cfg["sfm_noise"], size=(int(keep.sum()), 3))
    n_float = int(round(cfg["floater_frac"] * len(kept)))
    floaters = rng.uniform(BOX_LO - np.array([0.0, 0.0, 1.0]), BOX_HI, size=(n_float, 3))
    cloud = np.concatenate([kept, floaters], 0)
    cloud = cloud[rng.permutation(len(cloud))]
    return cloud.astype(np.float32)


def intrinsics():
    h, w = SIZE
    return np.array([[FOCAL, 0, w / 2], [0, FOCAL, h / 2], [0, 0, 1]], np.float64)


def ring_center(ang):
    rad = 1.0 + 0.25 * np.sin(3 * ang)
    return np.array([rad * np.cos(ang), 0.45 * np.sin(2 * ang), 1.0 + rad * np.sin(ang)]), rad


def mapping_views(world, cfg):
    pts, colors, feats = world
    K = intrinsics()
    out = {"names": [], "R": [], "t": [], "image": [], "feature": []}
    for j in range(cfg["n_map"]):
        ang = 2 * np.pi * (j + 0.5) / cfg["n_map"]
        c, _ = ring_center(ang)
        R = _look_at(c, TARGET)
        t = -R @ c
        img, fmap, _, _ = _render(pts, colors, feats, R, t, K, SIZE)
        out["names"].append(f"map_{j:03d}")
        out["R"].append(R)
        out["t"].append(t)
        out["image"].append(_to_u8(img))
        out["feature"].append(_quantize(fmap))
    return out


def _roll(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def _occluders(rng, h, w, cfg):
    mask = np.zeros((h, w), bool)
    feat = np.zeros((h, w, DIM), np.float32)
    col = np.zeros((h, w, 3), np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(int(rng.integers(0, cfg["occ_max"] + 1))):
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        ay, ax = rng.uniform(cfg["occ_lo"], cfg["occ_hi"], size=2) / 2
        th = rng.uniform(0, np.pi)
        dy, dx = yy - cy, xx - cx
        u = dx * np.cos(th) + dy * np.sin(th)
        v = -dx * np.sin(th) + dy * np.cos(th)
        m = (u / ax) ** 2 + (v / ay) ** 2 <= 1.0
        base = _normalize(rng.normal(size=DIM))
        grad = rng.normal(size=(2, DIM)) * 0.04
        f = base[None, None] + dx[..., None] * grad[0] + dy[..., None] * grad[1]
        feat[m] = f[m]
        col[m] = rng.uniform(0, 1, size=3)
        mask |= m
    return mask, feat, col


def make_queries(world, cfg, split):
    pts, colors, feats = world
    seed = DEV_SEED if split == "dev" else TEST_SEED
    n = cfg["n_dev"] if split == "dev" else cfg["n_test"]
    rng = np.random.default_rng(seed)
    K = intrinsics()
    h, w = SIZE
    ids, labels, images, features = [], {}, [], []
    used = set()
    for _ in range(n):
        ang = rng.uniform(0, 2 * np.pi)
        c, rad = ring_center(ang)
        dr = rng.uniform(-cfg["rad_jit"], cfg["rad_jit"])
        c = c + np.array([dr * np.cos(ang), rng.uniform(-cfg["h_jit"], cfg["h_jit"]), dr * np.sin(ang)])
        tgt = TARGET + rng.uniform(-1, 1, size=3) * np.array([cfg["tgt_jit"], 0.6 * cfg["tgt_jit"], cfg["tgt_jit"]])
        R = _roll(rng.uniform(-cfg["roll_deg"], cfg["roll_deg"])) @ _look_at(c, tgt)
        t = -R @ c
        img, fmap, _, alpha = _render(pts, colors, feats, R, t, K, SIZE)
        covered = alpha > 0.02
        # appearance change in descriptor space
        gamma = rng.uniform(0.0, cfg["illum_hi"])
        M = rng.normal(size=(DIM, DIM)) / np.sqrt(DIM)
        f = fmap + gamma * (fmap @ M)
        # occluding objects
        occ, occ_f, occ_c = _occluders(rng, h, w, cfg)
        f[occ] = occ_f[occ]
        covered = covered | occ
        # sensor noise
        sig = rng.uniform(cfg["noise_lo"], cfg["noise_hi"])
        f = f + sig * rng.normal(size=f.shape)
        f[~covered] = 0.0
        f = _normalize(f) * covered[..., None]
        img = img.copy()
        img[occ] = occ_c[occ]
        gain, gam = rng.uniform(0.7, 1.3), rng.uniform(0.8, 1.25)
        img = np.clip(gain * np.clip(img, 0, 1) ** gam + rng.normal(scale=0.02, size=img.shape), 0, 1)
        while True:
            qid = "q" + hashlib.sha1(f"{SPLIT_SALT[split]}-{rng.integers(1 << 62)}".encode()).hexdigest()[:10]
            if qid not in used:
                used.add(qid)
                break
        ids.append(qid)
        labels[qid] = {"R": R.tolist(), "t": t.tolist()}
        images.append(_to_u8(img))
        features.append(_quantize(f))
    order = np.argsort(ids)
    ids = [ids[i] for i in order]
    images = [images[i] for i in order]
    features = [features[i] for i in order]
    return ids, labels, images, features


def build(data_dir, labels_out, config=FINAL_CONFIG):
    cfg = CONFIGS[config]
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    world = make_world(cfg)
    K = intrinsics()
    mv = mapping_views(world, cfg)
    np.savez_compressed(
        data_dir / "mapping.npz",
        K=K, size=np.array(SIZE), points=make_sfm(world[0], cfg),
        names=np.array(mv["names"]), R=np.stack(mv["R"]), t=np.stack(mv["t"]),
        image=np.stack(mv["image"]), feature=np.stack(mv["feature"]),
    )
    for split in ("dev", "test"):
        ids, labels, images, features = make_queries(world, cfg, split)
        np.savez_compressed(
            data_dir / f"queries_{split}.npz",
            ids=np.array(ids), K=K, size=np.array(SIZE),
            image=np.stack(images), feature=np.stack(features),
        )
        payload = json.dumps({"unit_cm": 39.0, "poses": labels}, indent=1, sort_keys=True)
        if split == "dev":
            (data_dir / "dev_labels.json").write_text(payload)
        else:
            Path(labels_out).parent.mkdir(parents=True, exist_ok=True)
            Path(labels_out).write_text(payload)
    print(f"built config {config} -> {data_dir} (+ {labels_out})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/data/synthetic_stdloc")
    ap.add_argument("--labels", default="/home/user/eval/test/test_labels.json")
    ap.add_argument("--config", default=FINAL_CONFIG, choices=sorted(CONFIGS))
    a = ap.parse_args()
    build(a.data, a.labels, a.config)
