# Evaluation Targets

## Primary: synthetic_relocalization

Tests pose accuracy on the fixed synthetic relocalization benchmark.
- **Primary Metric:** recall_2cm_2deg (higher is better)
- **Metric:** median_translation_cm (lower is better)
- **Metric:** median_rotation_deg (lower is better)
- **Metric:** recall_5cm_5deg (higher is better)
- **Metric:** p90_translation_cm (lower is better)
- **Metric:** p90_rotation_deg (lower is better)
- **Metric:** recall_2cm_2deg (higher is better)
- **Metric:** valid_pose_fraction (higher is better)
- **Run:** `bash scripts/evaluate.sh checkpoints/stdloc_synth`
- **Reference mapping:** reproduced systems are reported under the closest paper comparison keys, `ACE_7scenes_avg` for the reference baseline and `STDLoc_7scenes_avg` for the incumbent reproduced system.
