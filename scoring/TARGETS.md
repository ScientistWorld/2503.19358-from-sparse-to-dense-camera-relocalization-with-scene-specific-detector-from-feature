# Evaluation Targets

## Primary: synthetic_relocalization

Tests pose accuracy on the fixed synthetic relocalization benchmark.
- **Metric:** median_translation_cm (lower is better)
- **Metric:** median_rotation_deg (lower is better)
- **Metric:** recall_5cm_5deg (higher is better)
- **Run:** `bash scripts/evaluate.sh checkpoints/stdloc_synth`
