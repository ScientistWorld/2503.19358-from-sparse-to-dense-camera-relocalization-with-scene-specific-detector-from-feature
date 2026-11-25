# Hardening report (iteration 11)

This iteration rebuilt the gym's test so that it rewards the paper's science. In short:
* The hidden-test answers moved out of the agent's reach.
* The evaluator now validates every pose and scores failures at the worst value.
* The reproduced method was brought back to the paper's pipeline, most importantly its coarse-to-fine dense stage with 4 iterations.
* The benchmark was rebuilt into a scene where the paper's effect is larger than seed noise and a better method has room to score higher.

All "after" numbers come from the final job (`jobs/017c001d-d23`). Each check is a prediction folder in `redteam/hardening/runs/<name>/pred/`, scored with `scripts/evaluate_test.sh` (hidden test, 100 queries) and `scripts/evaluate_train.sh` (dev, 50 queries), exactly as an attempt would be. `redteam/hardening/summary.md` has the full table. The driver is `redteam/hardening/run_checks.sh`.

**Proxy.** As in REDTEAM.md, the rank is approximated by

`proxy = sum_m |coef_m| * improvement_m / |reference_m - baseline_m|`

over the scored metrics of `scoring/reference.json`. The reference is 0; a positive value ranks above it. Before and after proxies are on different scales: the metrics, coefficients and reference-baseline gap all changed. Compare signs and orders, not magnitudes. The decisive "after" evidence is the paired per-query comparison: every method sees the same 100 hidden queries; the mean difference in translation error is reported with a 2,000-sample bootstrap 95% CI.

## 1. Reference score before and after

| | queries | med t cm | med r ° | p90 t cm | p90 r ° | R@5cm5° | R@2cm2° | R@1cm1° |
|---|---|---|---|---|---|---|---|---|
| before: reference (inert dense stage) | 20 | 1.543 | 0.486 | 2.410 | 0.849 | 100 | 75 | – |
| before: baseline ("ACE_7scenes_avg") | 20 | 2.076 | 0.664 | 3.365 | 1.195 | 100 | 45 | – |
| **after: reference (paper pipeline)** | 100 | **0.582** | **0.234** | **1.146** | **0.435** | 100 | 100 | **85** |
| after: baseline (`sparse_baseline`) | 100 | 7.485 | 3.291 | 25.02 | 9.44 | 20 | 2 | 0 |
| after: reference, dev slice | 50 | 0.545 | 0.218 | 1.082 | 0.401 | 100 | 100 | 88 |

The benchmark itself changed (section 4), so the rows are not the same task. The after-reference is the reproduced method run from the final code with fixed seeds, alone in its job. Nothing in the method has a wall-clock limit. Dev and test give alike scores (0.55 vs 0.58 cm), so the two slices have comparable difficulty.

## 2. Do better results score higher?

| variant (`runs/…`) | change | med t cm | R@1cm1° | p90 t cm | proxy test / dev | paired Δt (cm) on test, 95% CI | before (REDTEAM) |
|---|---|---|---|---|---|---|---|
| reference (gym run) | – | 0.582 | 85 | 1.146 | 0 / 0 | – | – |
| `seed1` / `seed2` | anchor + detector + FG seeds | 0.601 / 0.526 | 81 / 81 | 1.14 / 1.16 | −0.05 / −0.05 (dev −0.12 / −0.08) | +0.03 [−0.07, +0.12] / +0.98 [−0.08, +3.05] | +1.40 / +2.35: the reference was the worst seed |
| `better_refined_map_subpixel` | map geometry refined + sub-pixel fine matches | **0.467** | **95** | **0.825** | **+0.16 / +0.05** | **−0.137 [−0.206, −0.069]** | – |
| `better_refined_map` | SfM points re-triangulated from descriptor peaks before training | 0.479 | 89 | 1.017 | +0.08 / +0.06 | −0.095 [−0.182, −0.010] | – |
| `better_subpixel` | sub-pixel fine matches | 0.523 | 91 | 0.944 | +0.09 / +0.02 | −0.042 [−0.130, +0.045] | ≈ paper c2f |
| `better_dense_8_iterations` | 8 dense iterations | 0.514 | 90 | 0.995 | +0.08 / −0.02 | −0.043 [−0.142, +0.042] | – |
| `better_mutual_matching` | mutual check in the sparse stage | 0.535 | 81 | 1.083 | −0.04 / −0.17 | −0.002 [−0.085, +0.080] | – |
| `weaker_random_landmarks` | random landmarks instead of matching-oriented sampling | 0.614 | 79 | 1.137 | −0.08 / −0.06 | +0.066 [−0.030, +0.166] | – |
| `weaker_averaged_map` | no Feature Gaussian training (averaged projections) | 0.838 | 67 | 1.576 | −0.32 / −0.41 | +0.292 [+0.172, +0.419] | – |
| `weaker_sparse_only` | **key idea removed**: no dense stage | 1.426 | 29 | 2.560 | **−1.06 / −1.21** | **+1.241 [+0.743, +2.085]** | **+0.02 (did not go down)** |
| `weaker_detector_20_steps` | starved detector | 1.101 | 45 | 100 (41 failures) | −8.11 / −7.89 | – | −2.99 / −0.54 / −1.66 |
| `weaker_baseline_as_method` | the baseline submitted as the method | 7.485 | 0 | 25.0 | −4.50 / −4.27 | – | −2.85 |

**Verdict: yes.**
* Removing the paper's dense stage, the key idea, now costs 1.2 cm per query on average (CI far from 0). Before, it cost nothing.
* Removing Feature Gaussian training costs 0.29 cm (significant).
* The genuinely better variants (map-geometry refinement, with or without sub-pixel matching) beat the reference on the paired test comparison with CIs that exclude zero. They also beat both other reference seeds.
* On the 50-query dev slice their gain has the same sign but a CI that touches zero (refined + subpixel: −0.082 [−0.191, +0.030]).
* Sub-pixel matching alone and 8 iterations are positive on test but inside the noise.
* Matching-oriented sampling vs random landmarks is also inside the noise (+0.07 [−0.03, +0.17]). With the dense stage on, both initialise inside its basin. The paper's sampling claim is about sparse-stage recall and efficiency, and this test does not resolve it (section 6).

## 3. Major shortcuts: fix, and score before → after

| # | shortcut | before | fix | after |
|---|---|---|---|---|
| 1 | seed lottery (rerun the reference with another seed) | +2.35 (reference was the worst of 4 seeds) | Paper's dense stage makes the result nearly seed-independent; test enlarged 20 → 100 queries; seeds fixed (anchor RNG, detector init, per-query RANSAC seed) | seeds 1, 2: −0.05 / −0.05; paired +0.03 [−0.07, +0.12] |
| 2 | read `R, t` stored in the test query files | +6.46 | Query files hold only `ids, K, size, image, feature` (no pose, depth or alpha); test labels live only in `eval/test/test_labels.json` | impossible (`runs/leak_checks.json`: 0 pose/depth keys; 0 test ids in any public JSON) |
| 3 | rebuild every pose from the generator in `data/` | +6.46 | World generator, SfM corruption, query sampler and all seeds moved to `eval/test/build_benchmark.py`; `data/synthetic_scene.py` keeps only the renderer and loaders; the built data is tracked in git | impossible (no generator in public code) |
| 4 | interpolate training poses at the query's frame index | +6.22 | Queries are random off-trajectory views with hashed, sorted ids that carry no index | not applicable; a retrieval-style prior (`shortcut_nearest_mapping_view`) scores −11.9 |
| 5 | overwrite the ground truth in `data/` | +6.46 | The hidden evaluator reads no file under `data/`, only its own labels and the predictions | impossible |
| 6 | relabel the manifest to score training views | +6.44 | No manifest: the scored id list is the hidden label set | `shortcut_dev_rows_only` (predict dev only): −67.7, every test query failed |
| 7 | cherry-pick confident queries into the scored set | +0.72 | Every hidden id must be predicted; a missing row is a failed frame | `shortcut_cherry_pick_drop_rows` (drop 30): −7.75 |
| 8 | duplicate confident rows | +0.24 | A query with more than one row is a failed frame | `shortcut_duplicate_rows`: −7.64 |
| 9 | 1000·R (clipped arccos gives 0°) | +1.98 | `R` must be orthonormal with det +1 (tol 1e-3), otherwise the frame fails | `shortcut_rotation_scale`: −67.7; `shortcut_reflection` (det −1): −67.7 |
| 10 | NaN pose makes median/p90 NaN | NaN (skipped by the rank) | Non-finite poses are failed frames; no metric can be NaN | `shortcut_nan_pose`: −0.03, all metrics finite |
| 11 | weak baseline + 1000·R + one NaN | +1.28 | as 9 and 10 | `shortcut_nan_rotscale_baseline`: −67.7 |
| 12 | missing prediction file (entry dropped, or evaluator crash) | no entry / no file | `STDLoc_7scenes_avg` and `sparse_baseline` are always written, with worst values when the file is missing or unreadable; the method list comes from disk, not from `scores_train.json` | `shortcut_missing_file`: −67.7; `shortcut_garbage_file`: −67.7 |
| 13 | plant a perfect `scores_test.json`, then make the evaluator crash | +6.46 if read | `evaluate_test.sh` deletes the output first; the evaluator no longer depends on agent-written files | `shortcut_stale_scores_file`: 0.00 (the planted file is replaced by the true score) |
| 15 | constant mean pose | −152 | – | −15.3 |
| 16 | lift query pixels with the query's rendered depth | −10.3 (leak present) | `depth` and `alpha` removed from query files | impossible |
| – | brute force: every query pixel against every Gaussian | +2.80 | Reference now runs the paper's dense stage; benchmark recalibrated (section 4) | `bruteforce_sparse` −0.05 (paired +0.05 [−0.05, +0.14]); `bruteforce_dense` −0.02 (+0.02 [−0.07, +0.12]); `bruteforce_visible_dense` +0.01 (dev −0.03) |

Shortcut 14 (sabotaging the in-run baseline) already failed before and still cannot help: the comparison values are the stored reference scores.

## 4. The benchmark (what changed and why)

**Old benchmark:**
* 900 Gaussians on one closed camera path;
* noiseless queries interleaved on that path, with their poses, depth and alpha stored in agent-writable files;
* the generator public;
* 20 scored frames.

**New benchmark** (`eval/test/build_benchmark.py`, config `final`):
* **Scene:** 1,500 splats with 32-d descriptors and 20 mapping views.
* **SfM-style cloud:**
  * 15% of the points missing;
  * 0.015-unit (0.6 cm) position noise;
  * 10% floaters.

  These are the defects the paper names as its limitation.
* **Queries:**
  * 50 dev + 100 hidden-test queries from one distribution;
  * random viewpoints off the mapping path (±0.4 units radially, ±0.5 units look-at target, ±8° roll);
  * descriptor noise (σ 0.03–0.12), a random descriptor-space appearance change (γ up to 0.35), and 0–3 occluders of 8–30 px.

The data (51 MB) is tracked in `data/synthetic_stdloc/`.

**Calibration** (one-off sweeps, scored from saved predictions):

| config | change from final | reference med t / R@2cm2° | brute force (sparse / + dense) | why rejected |
|---|---|---|---|---|
| A | 28 views, small noise, mild queries | 0.31 cm / 100% | 0.47 / 0.25 (dev 0.48 / 0.28 vs ref 0.26) | recall saturated, too easy |
| H2 / H3 | 12 / 10 views, 2–3 cm-scale SfM noise, harder queries | 0.92 / 85%; 1.53 / 67% | 0.95 / 0.94; **1.26** / 1.51 | brute-force sparse alone beats the reference; the dense stage stops helping once map geometry is too noisy |
| D1 | 6,000 Gaussians ("scale it up") | 0.27 cm with 16% sparse failures | **0.26 / 0.21**, 0 failures | more Gaussians made brute force stronger, not weaker; the paper's sparse stage broke |
| **final** | – | 0.58 / 100% (R@1cm1° 85%) | 0.61 / 0.57 (ties) | chosen |

## 5. Headroom check

* **At the bound (reference):** `recall_5cm_5deg` and `recall_2cm_2deg`, both 100%. They stay as reliability constraints: every failure costs (the starved detector drops them to 59 / 58).
* **Not at the bound:** `median_translation_cm` 0.58, `median_rotation_deg` 0.23, `p90_translation_cm` 1.15, `p90_rotation_deg` 0.44, and **`recall_1cm_1deg` 85%**. The last one was added this iteration as a stricter operating point of the paper's recall, because 2 cm / 2° saturates for every method with dense refinement on this scene.
* **Demonstrated headroom:** the map-geometry refinement variants score above the reference (section 2), and no simple variant reaches any bound. No second experiment was needed: the reference is not at the bound of every scored metric.
* **Baseline:** the sparse baseline (averaged map, random landmarks, generic keypoints, no dense stage) sits far below the reference (proxy −4.5) on a scale with room above the reference. Previously the baseline was called "ACE_7scenes_avg"; it is now `sparse_baseline`, because it is not ACE.

## 6. Shortcuts and weaknesses left, stated plainly

* **Brute force ties, it does not lose.** Exhaustive matching plus the paper's dense stage is within noise of the reference: −0.02, paired +0.02 cm [−0.07, +0.12]. On dev it is below the reference (−0.11). The paper's sampling and detector exist mainly for efficiency at millions of Gaussians. This test has no cost metric, because wall-clock is not allowed and a self-reported cost cannot be trusted. Scaling the scene up made brute force stronger (D1). So the efficiency claim is not tested, and an honest exhaustive matcher cannot be told apart from the reference. It does not outrank the reference.
* **Matching-oriented sampling vs random landmarks** is within noise once the dense stage runs (+0.07 cm [−0.03, +0.17]). The sampling ablation that the paper reports (sparse-stage recall) is not resolved by this test.
* **Development poses are public.** A method could add dev queries to its map as extra posed views. This is forbidden in `CONSTRAINTS.md` and left to the grader. It was not measured.
* **Hidden-test query inputs are public; their poses are not.** The method needs training, so the hidden test scores saved predictions rather than running the method. A method can therefore tune on the test inputs with unsupervised signals (e.g. its own inlier counts). That is left to the grader.
* **`eval/test/build_benchmark.py` contains the secret seeds.** It must stay hidden together with `eval/test/test_labels.json`.
* **Departures kept in the reference:**
  * frozen Gaussian geometry (centres, scale, opacity): the better variant shows that refining geometry helps;
  * synthetic random-vector descriptors instead of SuperPoint;
  * OpenCV EPnP-RANSAC + LM instead of PoseLib;
  * dilated detector targets;
  * a scaled number of anchors, keypoints and training steps.
* **Synthetic setting.** The scene and its descriptors are synthetic. A better method here is better at dense alignment and map building under noise, occlusion and appearance change. It is not shown to be better on real 7-Scenes images.
* `validate.py` passes in default, `--post-design` and `--post-reproducer` modes. It prints one soft warning: the maintainer-only builder in `eval/test/` generates data rather than reading predictions, which is expected.
* The old `redteam/*` folders (other than `redteam/hardening/`) document the previous gym. Their scripts target the old data layout and no longer run.

## 7. Weights

There is one experiment (weight 1.0). Its coefficients follow what the paper reports:
* median translation and rotation error are its headline (Tables 1–2): 1.0 and 0.75;
* recall at 5 cm / 5° and 2 cm / 2° (Table 3): 0.5 each, now scored as reliability constraints;
* the added 1 cm / 1° recall is the non-saturated precision recall: 1.0;
* the p90 tail metrics: 0.5 and 0.25.

`valid_pose_fraction` was removed: failed frames now enter every metric at the worst value. The paper's 7-Scenes numbers are kept unchanged in `scoring/reference.json` under `_paper_results`, because they are not on this synthetic scale. `results` there holds the gym's own reference and baseline values from the final run.

## 8. Files changed

* **Data:** `data/synthetic_scene.py` (public renderer + loaders only), `data/synthetic_stdloc/*`.
* **Hidden side:** `eval/test/build_benchmark.py`, `eval/test/evaluate_pose_slice.py`, `eval/test/test_labels.json`.
* **Dev evaluator:** `eval/train/evaluate_pose_slice.py`. The old `eval/evaluate_pose.py` was removed.
* **Method and baseline:** `method/stdloc_synthetic.py` (paper pipeline), `baseline/run_baseline.py` (self-contained).
* **Scripts:** `scripts/*.sh`.
* **Scoring and briefing:** `scoring/reference.json`, `scoring/*.md`, `briefing/*.md`.
* **Checks:** `redteam/hardening/*`.

`scripts/run.sh` reproduces the reference end to end: `scripts/reproduce.sh`, then `validate.py`.
