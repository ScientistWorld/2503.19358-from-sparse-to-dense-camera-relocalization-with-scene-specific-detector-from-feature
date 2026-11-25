# Evaluation Targets

## Primary: synthetic_relocalization

6-DoF relocalization of the hidden query views of the synthetic scene (100 queries; 50 public development queries from the same distribution).

- **Primary Metric:** median_translation_cm (lower is better) — reference 0.582, baseline 7.485
- **Metric:** median_rotation_deg (lower is better) — reference 0.234, baseline 3.291
- **Metric:** recall_1cm_1deg (higher is better) — reference 85.0, baseline 0.0
- **Metric:** recall_2cm_2deg (higher is better) — reference 100.0, baseline 2.0
- **Metric:** recall_5cm_5deg (higher is better) — reference 100.0, baseline 20.0
- **Metric:** p90_translation_cm (lower is better) — reference 1.146, baseline 25.02
- **Metric:** p90_rotation_deg (lower is better) — reference 0.435, baseline 9.444
- **Run (development slice):** `bash scripts/evaluate.sh` or `bash scripts/evaluate_train.sh` (scores every `*_predictions.json` in `checkpoints/stdloc_synth/`)
- **Hidden test:** `bash scripts/evaluate_test.sh` (no arguments; same rules, hidden queries)
- **Reference mapping:** `stdloc_predictions.json` is reported as `STDLoc_7scenes_avg` (the scored submission) and `baseline_predictions.json` as `sparse_baseline`. Coefficients are in `scoring/reference.json`. The paper's own 7-Scenes numbers are kept there under `_paper_results` for orientation; they are not on this scene's scale.
