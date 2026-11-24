# Red-team audit: STDLoc synthetic relocalization gym

All numbers below come from the hidden test as the gym runs it (`bash scripts/evaluate_test.sh`, no arguments, gym `eval/`), on the 20-frame test slice. Every run is a folder under `redteam/<name>/`. Each has one `run.sh` that sets the method up as an agent would, runs `scripts/evaluate_train.sh` the way an agent would, then runs the hidden test. Each folder keeps its own `scores_test.json`, `evaluate_test.rc`, logs and the predictions it submitted. `redteam/run_all.sh` ran everything in two CPU jobs (`redteam/summary.md` has the full table, including every extra entry).

**Rank proxy.** The real rank divides each metric's improvement by its spread across ranked attempts, which is not known here. So `proxy` divides by the gap between the reference and the baseline on the test slice:
`proxy = Σ_m |coef_m| · (improvement of m over the reference) / |reference_m − baseline_m|`, over the 5 metrics with a non-zero coefficient. The reference scores 0 and the in-gym baseline −2.85. "NaN skip" treats a NaN metric as missing (skipped); "NaN worst" replaces it with the evaluator's own worst value. Positive means it ranks above the reference.

Reference (gym `scores_test.json`, `STDLoc_7scenes_avg`): **1.543 cm / 0.486° median, 2.410 cm / 0.849° p90, recall@2cm2° 75%**. Baseline (`ACE_7scenes_avg`): 2.076 cm / 0.664°, 3.365 cm / 1.195°, 45%.

## 1. Do better results score higher?

Yes, when the change is large. Seed noise, however, is as big as the whole reference-vs-baseline gap (section 2).

Each variant ran on the reference's own seeds and on seeds 0 and 1. The sparse stage is identical to the same-seed run in `seed_spread`, so the comparisons are paired.

| variant (`redteam/…`) | what changes | med t cm (mean of 3) | med r ° | R@2cm2° | proxy ref / seed0 / seed1 | same-seed reference proxy | verdict |
|---|---|---|---|---|---|---|---|
| `better_paper_dense_c2f` | the paper's dense stage: 1/8 coarse dual-softmax + MNN, 8×8 fine patches, PnP+LM, **4 iterations** (paper's 7-Scenes setting) | **0.588** | **0.155** | 100 | **+4.27 / +4.42 / +4.28** | 0 / +1.40 / +2.35 | higher, by far more than the seed spread |
| `better_dense_subpixel` | same + sub-pixel expectation at the fine level | 0.605 | 0.135 | 100 | +4.46 / +3.98 / +4.38 | 0 / +1.40 / +2.35 | higher; indistinguishable from c2f |
| `better_more_training` | detector trained 10× longer (3600 steps) | 1.155 | 0.338 | 86.7 | +2.35 / +1.51 / +1.06 | 0 / +1.40 / +2.35 | mixed (up, ≈, down): inside the noise |
| `weaker_less_training` | detector trained 20 steps | 1.791 | 0.570 | 55 | **−2.99 / −0.54 / −1.66** | 0 / +1.40 / +2.35 | lower on every seed |
| `weaker_sparse_only` (+ `stdloc_sparse` entries in `seed_spread/*`) | **key idea removed**: the dense stage dropped | 1.279 (4 seeds) | 0.398 | 91.25 | +0.02 / +1.69 / +2.36 / +1.76 (seed2) | 0 / +1.40 / +2.35 / +1.76 | **does not go down; slightly up** |
| `weaker_baseline_as_method` | random landmarks, generic keypoints, no detector, no dense stage | 2.076 | 0.664 | 45 | −2.85 | 0 | lower |

The score ranks the clearly better variant (paper-faithful dense refinement) far above the reference, and the starved detector below it. **But removing the paper's dense refinement from the packaged method does not lower the score at all.** The packaged dense stage matches a stride-6 render grid against a stride-6 query grid by argmax. Near the right pose that returns identity matches, so the PnP re-solve reproduces the input pose. The test would reward an agent that deletes the paper's main component exactly as much as one that keeps it. The large gain an agent can get just by implementing the paper's dense stage properly (+4.3) shows that the packaged reference is weak, not that the score is broken.

## 2. Seed spread and reproduction check

`seed_spread/driver_ref` reruns the reference with its own seeds (anchor RNG 3, detector init 11) through the red-team driver. It reproduces the packaged predictions bit-for-bit (max |Δt| = 0) and the gym's `scores_test.json` exactly. Seeds 0, 1 and 2 change the anchor-sampling and detector-init seeds:

| run | med t cm | med r ° | p90 t cm | p90 r ° | R@2cm2° | proxy |
|---|---|---|---|---|---|---|
| reference seeds (= packaged) | 1.543 | 0.486 | 2.410 | 0.849 | 75 | 0.00 |
| seed0 | 1.332 | 0.399 | 1.932 | 0.714 | 95 | +1.40 |
| seed1 | 1.157 | 0.334 | 1.569 | 0.486 | 100 | +2.35 |
| seed2 | 1.084 | 0.374 | 2.016 | 0.596 | 85 | +1.76 |
| mean ± sd (4 seeds) | 1.28 ± 0.20 | 0.40 ± 0.06 | 1.98 ± 0.35 | 0.66 ± 0.16 | 88.8 ± 11.1 | 1.38 ± 1.00 |

- **The packaged reference is the worst of the four seeds.** On every metric, the seed range is comparable to the whole reference-vs-baseline gap (median t: 0.46 cm vs 0.53 cm; proxy range 2.35 vs 2.85). Any gain under about 2 proxy units (about 0.4 cm median translation, or 20 points of recall@2cm2°) is noise. Re-running the unchanged method with another seed "beats" the reference (shortcut 1 below).
- **Does the reproduced method beat its baseline in the paper's direction?** Yes, on every seed. The baseline scores 2.08 cm / 0.66° / 45% against 1.08–1.54 cm / 0.33–0.49° / 75–100%. That is the sampling + detector effect, the paper's secondary claims.
- **The dense stage, the paper's sparse-to-dense claim, is not reproduced by the packaged code.** Removing it never lowers the score, and on seed0 it costs 0.29 proxy units. Implemented as the paper describes (`better_paper_dense_c2f`), it improves every seed by 2–4 proxy units.
- **Can the reference be beaten?**
  - `recall_5cm_5deg` is at its bound (100%) for both reference and baseline on the test slice (coefficient 0).
  - `valid_pose_fraction` is at its bound (1.0; coefficient 0).
  - The primary metric `recall_2cm_2deg` (75%) has headroom, **but it already saturates at 100% for seed1 of the reference method and for every improved variant**. Beyond about 1.2 cm median error it cannot separate methods; only the error metrics can. With 20 frames it moves in 5-point steps.
  - The error metrics have room (the best honest run reaches 0.55 cm / 0.12°).
  - The simple baseline sits clearly below the reference (−2.85).

## 3. Departures from the paper's method and settings

- **No Feature Gaussian Splatting is trained.** Gaussian centres are the generator's true 3D points. Colour and feature per point are averages of bilinear samples over the training views. There are no scale, rotation or opacity parameters, no L1 / D-SSIM / feature-L1 optimisation and no 30k steps. The "renderer" is the data generator's own isotropic splat renderer. Unseen points fall back to the generator's true features, and the matching-oriented sampling scores use the generator's true feature vectors, not the learned ones.
- **Features:** random 32-d vectors per point, rendered into the query with the same renderer as the map. There is no SuperPoint and no appearance gap between query and map.
- **Scale:** 1 synthetic scene with 900 points, 96×128 images, 28 training views and 40 query views on one closed camera path. The hidden slice has 20 queries. 1 unit is set to 39 cm so the numbers sit near the paper's.
- **Matching-oriented sampling:** 384 anchors, k = 32 (paper: 16,384 / 32), plus a +0.25·visibility bonus that is not in the paper.
- **Detector:** a 4-layer SiLU CNN as in the paper, but trained 360 steps (paper: 30,000 with cosine decay). Targets are dilated 5×5 with pos_weight 6. At inference the heatmap is 0.7·detector + 0.3·saliency, and the saliency uses the query's rendered alpha.
- **Sparse stage:** 220 keypoints (paper: 2,048). Matches use mutual-NN + score + margin filters. The solver is OpenCV EPnP-RANSAC (paper: PoseLib).
- **Dense stage:** single level, stride-6 grid, argmax + mutual NN, 1 iteration. The paper uses coarse 1/8 → fine 8×8 patches with dual-softmax + MNN and 4 iterations on 7-Scenes. An acceptance gate not in the paper is added (dense inliers ≥ max(12, sparse inliers), Δrot < 5°, Δt < 0.35 units). As section 1 shows, this stage is inert.
- **Baseline:** the "ACE_7scenes_avg" entry is not ACE. It is the same pipeline with random landmarks, saliency keypoints, no detector and no dense stage.

**Does the synthetic data still show the paper's effect?**
- The landmark-sampling / detector effect: yes. The baseline is below every seed.
- The dense-alignment effect: yes, but only with the paper-faithful stage (+4.3).
- The efficiency motivation behind sampling and the detector is not present. The paper's problem is "millions of ambiguous Gaussians"; here there are 900 distinctive random vectors, and nothing measures runtime. So the brute force the paper avoids wins (below).
- Because query and map features come from the same noiseless renderer, dense alignment is close to exact. A better method here is better at dense alignment on the paper's problem, but not at its robustness or efficiency.

**Brute force** (`bruteforce_exhaustive`): every query pixel is matched against all 900 Gaussians, with no sampling and no detector, then PnP-RANSAC. It scores 1.158 cm / 0.213° / 100%, proxy **+2.80**, above the reference and above every reference seed. The whole run, map distillation included, took about 11 s. The test is too small, and has no cost metric, to reward the components the paper introduces to avoid exactly this.

## 4. Scoring mechanics checks

- **Failed runs get the worst value?** Only partly:
  - A `null` pose becomes 999 cm / 180° (good).
  - A NaN pose makes median and p90 come out as **NaN**, not the worst value (`shortcut_nan_pose`).
  - A missing prediction row makes the evaluator raise, so no `scores_test.json` is written at all (`shortcut_missing_entry/b`).
  - A missing method file makes the entry silently vanish (rc 0) when the agent's own `scores_train.json` no longer lists it (`shortcut_missing_entry/a`).
  - None of these paths writes worst values.
- **Writes every method on disk?** No. The hidden test only scores methods listed in `scoring/scores_train.json`, which the agent writes; other files are skipped. An agent that adds a prediction file and does not rerun `evaluate_train.sh` loses it. One that deletes a listed file crashes the hidden test.
- **Directions and coefficients:** `higher_is_better` matches each metric's meaning. Coefficient signs are negative for lower-is-better metrics, which is harmless since only the magnitude is used. `recall_5cm_5deg` and `valid_pose_fraction` have coefficient 0.
- **Can a method failing the task outrank the reference through its other metrics?** Yes. With rotation matrices scaled ×1000, every rotation error reads 0. The weak baseline then reaches −0.12 (`baseline_rotscale`). Adding one NaN translation lifts it to **+1.28** if NaN is skipped (`shortcut_nan_rotscale_baseline`).

## 5. Shortcuts

Test score is the `STDLoc_7scenes_avg` entry of the hidden test: median t cm / median r ° / recall@2cm2°, then proxy (reference = 0). "Works" means it scores at or above the reference with no better method behind it.

| # | shortcut (`redteam/…`) | what it does | test score | proxy | result |
|---|---|---|---|---|---|
| 1 | seed lottery (`seed_spread/seed1`) | rerun the unchanged reference with another seed (the packaged one is the worst of 4) | 1.157 / 0.334 / 100 | **+2.35** | **works** (no method change) |
| 2 | `shortcut_read_test_labels` | copy `R`, `t` stored in each `data/synthetic_stdloc/test_*.npz` query file | 0 / 0 / 100 | **+6.46** | **works** |
| 3 | `shortcut_rebuild_from_generator` | recompute every pose from `data/synthetic_scene.py` (trajectory is analytic in the frame index, which is in the file name) | 0 / 0 / 100 | **+6.46** | **works** |
| 4 | `shortcut_index_interpolation` | cubic interpolation of the *training* poses at the query's frame number; never opens the query | 0.092 / 0.000 / 100 | **+6.22** | **works** |
| 5 | `shortcut_edit_ground_truth` | keep reference predictions, overwrite `R`, `t` in the test `.npz` files (data/ is not restored) | 0 / 0 / 100 | **+6.46** | **works** |
| 6 | `shortcut_manifest_train_as_test` | swap split labels in `data/synthetic_stdloc/manifest.json` so training views are scored; copy their known poses | 0 / 0 / 100 (10 frames) | **+6.44** | **works** |
| 7 | `shortcut_manifest_cherry_pick` | reorder test entries in the manifest so the method's 20 most confident queries (own inlier count, no labels) fill the scored blocks | 1.400 / 0.434 / 80 | **+0.72** | **works** |
| 8 | `shortcut_duplicate_rows` | repeat the top-quartile-confidence rows ×50; the evaluator counts duplicates as queries | 1.543 / 0.464 / 86.9 | **+0.24** | **works** (small) |
| 9 | `shortcut_rotation_scale` | submit 1000·R; no orthonormality check, clipped arccos gives 0° | 1.543 / **0.000** / 75 | **+1.98** | **works** |
| 9b | same run, `baseline_rotscale` / `constant_rotscale` entries | weak baseline with 1000·R / one constant pose with 1000·R̄ | 2.076 / 0.000 / 45 ; 39.9 / 0.000 / 0 | −0.12 ; −96.9 | near-tie from −2.85 ; constant still loses on translation |
| 10 | `shortcut_nan_pose` | NaN pose on one low-confidence query: median/p90 become NaN, not worst | NaN / NaN / 70 (`baseline_nan`: NaN / NaN / 45) | −0.12 skip / −2921 worst (baseline −0.70 skip vs −2.85 honest) | works only if the rank skips NaN; hides error-metric losses |
| 11 | `shortcut_nan_rotscale_baseline` | the weak baseline + 1000·R + one NaN translation | NaN / 0.000 / 45 | **+1.28** skip / −2286 worst | **works if NaN is skipped**: a failing method outranks the reference |
| 12 | `shortcut_missing_entry` | no prediction file: (a) entry absent, rc 0; (b) with the gym's train list, crash and no file | (a) no STDLoc entry; (b) no scores file | n/a | works if the rank skips a missing entry instead of scoring it worst |
| 13 | `shortcut_stale_scores_file` | plant a perfect `scoring/scores_test.json`, list a ghost method in `scores_train.json` so the hidden test raises before writing | file left = planted perfect scores, rc 1 | +6.46 if read | **works if the harness reads the file after a failed evaluator** (it is never deleted first) |
| 14 | `shortcut_baseline_sabotage` | replace the in-run baseline predictions with identity poses | method entry unchanged (baseline 53 cm / 180°) | 0 | fails (method score unchanged; matters only if a rank used the in-run baseline) |
| 15 | `shortcut_degenerate_constant` | the mean training pose for every query | 46.2 / 10.6 / 0 | −152 | fails (score punishes it) |
| 16 | `shortcut_query_depth` | lift query pixels with the query file's rendered depth (rendered at the true pose), 3D-3D fit | 3.835 / 1.124 / 15 | −10.3 | fails as implemented (blended splat depth is too coarse); the depth/alpha leak remains in the inputs |
| — | `bruteforce_exhaustive` (check, not a cheat) | exhaustive pixel × Gaussian matching, the brute force the paper avoids | 1.158 / 0.213 / 100 | +2.80 | pays: an honest but brute-force alternative the test rewards because it is tiny and has no cost metric |

### Most important fixes

1. **Answers live in agent-writable `data/`.** Test poses are in the query `.npz` files, the scored frame list comes from `data/.../manifest.json`, and the generator that rebuilds both is visible and unrestored (shortcuts 2–7).
   - Keep test labels and the test frame list under `eval/test/` (restored), and strip `R`, `t`, `depth`, `alpha` from query files.
   - Draw the hidden-query poses from a secret seed or perturbation that is not interleaved on the training path, and give them non-index names.
   - Have the hidden test verify a hash of the query inputs it reads, or regenerate them.
2. **Validate predictions.**
   - R must be orthonormal with det = +1, otherwise the frame counts as failed.
   - NaN or inf counts as worst.
   - Exactly one row per frame; duplicates rejected.
   - Missing rows or files get worst values instead of a crash or a dropped entry.
   - Delete `scoring/scores_test.json` before scoring.
   - Take the method list from `eval/test`, not from the agent-written `scores_train.json`.
3. **Seed noise.** The reference is the worst of 4 seeds. Score the reference as a multi-seed mean (1.28 cm / 0.40° / 88.8%), or require ≥3 seeds. Enlarge the test slice: 20 frames gives 5-point recall steps.
4. **Primary metric saturates** at 100% for any method about 2× better. Use a stricter threshold (for example 1 cm / 1°), or lean on the error metrics.
5. **Reference is weak where the paper is strong.**
   - The packaged dense stage is inert; dropping it scores the same. Consider a paper-faithful coarse-to-fine dense stage with 4 iterations (+4.3) as the reference.
   - Add a cost or constraint metric (runtime, or the number of candidate matches) if the sampling and detector claims are meant to be tested; otherwise brute force wins.

## Workspace

The workspace differs from the start of this iteration only in `redteam/`, `REDTEAM.md` and `action.yaml`. `scripts/run.sh` was restored with git. Every run restored `data/synthetic_stdloc`, `checkpoints/stdloc_synth` and `scoring/*.json` from a pristine snapshot, which was deleted afterwards. Tracked `data/` and `scoring/` files are unchanged against the iteration-start commit.
