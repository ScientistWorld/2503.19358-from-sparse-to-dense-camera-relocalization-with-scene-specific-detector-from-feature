# Evaluation Targets

## Primary: synthetic_relocalization

Tests pose accuracy on the fixed synthetic relocalization benchmark.
- **Primary Metric:** recall_5cm_5deg (higher is better)
- **Metric:** median_translation_cm (lower is better)
- **Metric:** median_rotation_deg (lower is better)
- **Metric:** recall_5cm_5deg (higher is better)
- **Run:** `bash scripts/evaluate.sh checkpoints/stdloc_synth`
- **Reference mapping:** the reproduced synthetic baseline is reported under `ACE_7scenes_avg`, and the reproduced STDLoc pipeline is reported under `STDLoc_7scenes_avg`, to compare against the closest paper table entries.
