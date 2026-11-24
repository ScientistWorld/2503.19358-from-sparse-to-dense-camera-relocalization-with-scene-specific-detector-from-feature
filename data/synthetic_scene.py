"""Public utilities for the synthetic relocalization benchmark.

The benchmark files under ``data/synthetic_stdloc/`` are produced once by the
maintainers' scene builder (not shipped with the public data).  This module
only provides what any method needs to *use* them:

* ``look_at`` / ``project``: pinhole camera helpers (world-to-camera ``R, t``;
  a world point ``X`` maps to camera coordinates ``R @ X + t``).
* ``render_points``: the isotropic splat rasteriser used to produce every
  image in the benchmark (front-to-back alpha compositing of screen-space
  Gaussians with a fixed pixel radius and fixed peak opacity).  A method may
  use it to render its own map; the benchmark's scene itself is not public.
* ``load_mapping`` / ``load_queries`` / ``load_dev_labels``: readers for the
  shipped files (features are stored as int8 and de-quantised here).
"""
import json
import math
from pathlib import Path

import numpy as np

SPLAT_SIGMA_PX = 1.4
SPLAT_PEAK_OPACITY = 0.75
FEATURE_SCALE = 127.0


def look_at(camera_center, target=(0.0, 0.0, 4.5)):
    c = np.asarray(camera_center, np.float64)
    t = np.asarray(target, np.float64)
    z = t - c
    z /= np.linalg.norm(z)
    x = np.cross(z, np.array([0.0, 1.0, 0.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=0)


def project(points, R, t, K):
    pc = (np.asarray(R) @ np.asarray(points).T).T + np.asarray(t)[None]
    uv = (np.asarray(K) @ pc.T).T
    uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6)
    return uv, pc[:, 2]


def render_points(points, colors, feats, R, t, K, size, sigma=SPLAT_SIGMA_PX, opacity=SPLAT_PEAK_OPACITY):
    """Front-to-back splatting of isotropic screen-space Gaussians.

    Returns (rgb HxWx3, L2-normalised feature map HxWxD, blended depth HxW,
    accumulated alpha HxW).  Colour, feature and depth are alpha-normalised
    blends of the primitives covering each pixel.
    """
    h, w = int(size[0]), int(size[1])
    uv, z = project(points, R, t, K)
    feats = np.asarray(feats, np.float32)
    colors = np.asarray(colors, np.float32)
    img = np.zeros((h, w, 3), np.float32)
    fmap = np.zeros((h, w, feats.shape[1]), np.float32)
    depth = np.zeros((h, w), np.float32)
    alpha = np.zeros((h, w), np.float32)
    radius = int(math.ceil(3 * sigma))
    order = np.argsort(z, kind="stable")  # nearest first
    for i in order:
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
        a = (np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2 * sigma * sigma)) * opacity).astype(np.float32)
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


def dequantize_features(q):
    return np.asarray(q, np.float32) / FEATURE_SCALE


def load_mapping(data_dir):
    """Posed mapping views + sparse SfM-style point cloud."""
    m = np.load(Path(data_dir) / "mapping.npz")
    return {
        "K": m["K"].astype(np.float64),
        "size": tuple(int(s) for s in m["size"]),
        "points": m["points"].astype(np.float32),
        "names": [str(s) for s in m["names"]],
        "R": m["R"].astype(np.float64),
        "t": m["t"].astype(np.float64),
        "image": m["image"],
        "feature": dequantize_features(m["feature"]),
    }


def load_queries(data_dir, split):
    """Query images and feature maps for ``split`` in {"dev", "test"}; no poses."""
    q = np.load(Path(data_dir) / f"queries_{split}.npz")
    return {
        "ids": [str(s) for s in q["ids"]],
        "K": q["K"].astype(np.float64),
        "size": tuple(int(s) for s in q["size"]),
        "image": q["image"],
        "feature": dequantize_features(q["feature"]),
    }


def load_dev_labels(data_dir):
    """Public ground-truth poses of the development queries."""
    return json.loads((Path(data_dir) / "dev_labels.json").read_text())
