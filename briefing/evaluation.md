# Evaluation

## What a method submits

One JSON file per method in `checkpoints/stdloc_synth/`, named `<name>_predictions.json`:

```json
{"variant": "<name>", "results": [{"name": "<query id>", "R": [[...],[...],[...]], "t": [x, y, z]}, ...]}
```

`R, t` is the world-to-camera pose (a world point `X` maps to `R @ X + t`), the same convention as the mapping poses. The file must contain exactly one row for **every** dev and test query id. The file `stdloc_predictions.json` is the scored submission and is reported as `STDLoc_7scenes_avg`. `baseline_predictions.json` is reported as `sparse_baseline`. Every other file is reported under its own name.

## Metrics (experiment `synthetic_relocalization`)

Per query, the evaluator computes:
* the translation error: the distance between estimated and true camera centres, in cm (1 scene unit = 39 cm), capped at 100 cm;
* the rotation error: the geodesic angle in degrees.

It then reports:

| metric | direction | meaning |
|---|---|---|
| `median_translation_cm` (primary) | lower | median camera-centre error |
| `median_rotation_deg` | lower | median rotation error |
| `recall_1cm_1deg` | higher | % of queries within 1 cm and 1 deg |
| `recall_2cm_2deg` | higher | % within 2 cm and 2 deg |
| `recall_5cm_5deg` | higher | % within 5 cm and 5 deg |
| `p90_translation_cm` | lower | 90th-percentile translation error (failure tail) |
| `p90_rotation_deg` | lower | 90th-percentile rotation error |

**Failed frames.** A query counts as failed (100 cm / 180 deg) when any of these holds:
* its row is missing or duplicated;
* the pose is null, non-finite or malformed;
* `R` is not a rotation (orthonormal with determinant +1, tolerance 1e-3).

An unreadable or missing `stdloc_predictions.json` makes every query fail. Scores are always recomputed from the submitted poses.

## How to run

* `bash scripts/evaluate.sh [pred_dir]` scores the dev queries and writes `scoring/scores.json`.
* `bash scripts/evaluate_train.sh [pred_dir]` does the same and writes `scoring/scores_train.json`.
* The hidden test (`scripts/evaluate_test.sh`, no arguments) applies the same rules to the 100 test queries and writes `scoring/scores_test.json`. It scores every `*_predictions.json` in `checkpoints/stdloc_synth/` and never runs or retrains the method.
* `bash scripts/reproduce.sh` regenerates the included baseline and the reference system and scores them (CPU, about 5 minutes).

## Reference values (hidden test)

| system | med t cm | med r deg | R@1cm1deg | R@2cm2deg | R@5cm5deg | p90 t cm | p90 r deg |
|---|---|---|---|---|---|---|---|
| reference system (`STDLoc_7scenes_avg`) | 0.582 | 0.234 | 85 | 100 | 100 | 1.146 | 0.435 |
| sparse baseline (`sparse_baseline`) | 7.485 | 3.291 | 0 | 2 | 20 | 25.0 | 9.44 |

On the dev queries the reference system scores 0.545 cm / 0.218 deg / 88% R@1cm1deg.

For orientation only, the paper being reproduced reports 0.76 cm / 0.24 deg and 99.1% / 90.9% recall at 5cm5deg / 2cm2deg on the real 7-Scenes dataset. Those numbers are not on this synthetic scene's scale and are not targets (`scoring/reference.json`, `_paper_results`).
