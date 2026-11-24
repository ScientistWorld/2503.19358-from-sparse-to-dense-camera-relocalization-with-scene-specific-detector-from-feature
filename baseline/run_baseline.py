"""Reference baseline: sparse 2D-3D relocalization without the paper's components.

* map: every SfM point gets the average mapping-view descriptor at its projection
  (no rendering-loss training of the feature field);
* landmarks: 192 randomly sampled points (no matching-oriented sampling);
* keypoints: a scene-agnostic detector (descriptor-gradient magnitude + NMS);
* matching: mutual nearest neighbours, PnP + RANSAC (+ LM); no dense stage.

Self-contained (only uses data/), so it does not change when method/ changes.
Writes <out>/baseline_predictions.json for every dev and test query.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from data.synthetic_scene import load_mapping, load_queries, project


def _normalize(f):
    return f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-6)


def _bilinear(fmap, uv):
    h, w = fmap.shape[:2]
    x = np.clip(uv[:, 0], 0, w - 1)
    y = np.clip(uv[:, 1], 0, h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.clip(x0 + 1, 0, w - 1), np.clip(y0 + 1, 0, h - 1)
    wx, wy = (x - x0)[:, None], (y - y0)[:, None]
    return ((1 - wx) * (1 - wy) * fmap[y0, x0] + wx * (1 - wy) * fmap[y0, x1]
            + (1 - wx) * wy * fmap[y1, x0] + wx * wy * fmap[y1, x1])


def averaged_map(mp):
    pts = mp["points"]
    h, w = mp["size"]
    D = mp["feature"].shape[-1]
    feats = np.zeros((len(pts), D))
    cnt = np.zeros(len(pts))
    for v in range(len(mp["names"])):
        uv, z = project(pts, mp["R"][v], mp["t"][v], mp["K"])
        m = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        feats[m] += _bilinear(mp["feature"][v], uv[m])
        cnt[m] += 1
    return _normalize(feats).astype(np.float32), cnt


def generic_keypoints(qf, n=256, radius=4):
    g = np.zeros(qf.shape[:2], np.float32)
    for d in range(qf.shape[-1]):
        ch = np.ascontiguousarray(qf[..., d])
        gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=3)
        g += gx * gx + gy * gy
    g *= np.linalg.norm(qf, axis=-1) > 0.5
    pooled = cv2.dilate(g, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8))
    ys, xs = np.where((g >= pooled) & (g > 1e-6))
    order = np.argsort(-g[ys, xs], kind="stable")[:n]
    return np.stack([xs[order], ys[order]], 1).astype(np.float64)


def solve(kpts, desc, lm_xyz, lm_feat, K, seed):
    sim = desc @ lm_feat.T
    j = sim.argmax(1)
    mutual = sim.argmax(0)[j] == np.arange(len(j))
    qi = np.where(mutual)[0]
    if len(qi) < 8:
        return None
    cv2.setRNGSeed(int(seed) % 2147483647)
    ok, rvec, tvec, inl = cv2.solvePnPRansac(lm_xyz[j[qi]], kpts[qi], K, None, iterationsCount=2000,
                                             reprojectionError=3.0, confidence=0.9999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 8:
        return None
    inl = inl.reshape(-1)
    rvec, tvec = cv2.solvePnPRefineLM(lm_xyz[j[qi]][inl], kpts[qi][inl], K, None, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    return R, tvec.reshape(3)


def run(data_dir, out_dir, n_landmarks=192, seed=5):
    mp = load_mapping(data_dir)
    feats, cnt = averaged_map(mp)
    rng = np.random.default_rng(seed)
    cand = np.where(cnt >= 2)[0]
    lm = rng.choice(cand, min(n_landmarks, len(cand)), replace=False)
    lm_xyz = mp["points"][lm].astype(np.float64)
    lm_feat = feats[lm]
    results = []
    for split in ("dev", "test"):
        q = load_queries(data_dir, split)
        for qi, qid in enumerate(q["ids"]):
            qf = q["feature"][qi]
            kpts = generic_keypoints(qf)
            sol = None
            if len(kpts) >= 8:
                sol = solve(kpts, _normalize(_bilinear(qf, kpts)), lm_xyz, lm_feat, q["K"], int(qid[1:9], 16))
            results.append({"name": qid, "R": None if sol is None else sol[0].tolist(),
                            "t": None if sol is None else sol[1].tolist()})
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "baseline_predictions.json").write_text(json.dumps({"variant": "baseline", "results": results}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/data/synthetic_stdloc")
    ap.add_argument("--out", default="/home/user/checkpoints/stdloc_synth")
    a = ap.parse_args()
    run(a.data, a.out)
