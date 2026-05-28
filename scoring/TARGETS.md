# Evaluation Targets

## Primary: synthetic_relocalization

Tests pose accuracy on the fixed synthetic relocalization benchmark.
- **Metric:** median_translation_cm (lower is better)
- **Metric:** median_rotation_deg (lower is better)
- **Metric:** recall_5cm_5deg (higher is better)
- **Run:** `bash scripts/evaluate.sh checkpoints/stdloc_synth`
- **Reference mapping:** the reproduced synthetic baseline is reported under `ACE_7scenes_avg`, and the reproduced STDLoc pipeline is reported under `STDLoc_7scenes_avg`, to compare against the closest paper table entries.

## Secondary: synthetic_pipeline_ablation

Tests the paper's sparse-to-dense pipeline claim by comparing sparse-only STDLoc predictions with predictions after dense feature-field refinement.
- **Metric:** translation_improvement_pct (higher is better)
- **Metric:** recall_retention_pct (higher is better)
- **Run:** `bash scripts/method.sh`, then `bash scripts/evaluate.sh checkpoints/stdloc_synth`
- **Reference mapping:** `STDLoc_sparse_only` and `STDLoc_sparse_plus_dense_feature` correspond to the paper's sparse and sparse+dense feature rows in the pipeline ablation. The paper reports absolute Cambridge errors, while this scaled benchmark scores their relative improvement so the claim remains comparable across scene scale.
