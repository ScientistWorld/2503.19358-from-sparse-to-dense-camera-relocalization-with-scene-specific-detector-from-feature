# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-05-28 19:35] - none
- Read the paper and identified STDLoc's core components: Feature Gaussian field, matching-oriented sampling, scene-specific detector, sparse PnP, and dense feature refinement.
- Implemented a scaled synthetic reproduction environment and prepared a compute job to verify end-to-end execution.

### [2026-05-28 19:38] - none
- Audited the continued workspace and confirmed the method code implements STDLoc-specific computational stages rather than a generic surrogate.
- Fixed reference-score hygiene so paper reference values are not attributed to synthetic-only method names.
- Prepared a CPU smoke job to generate data, run baseline and STDLoc variants, and evaluate actual prediction artifacts.

### [2026-05-28 19:48] - none
- Job `56573bf7-ebb` generated data and evaluated the baseline, but STDLoc crashed during detector training.
- Fixed detector target indexing by clamping rounded projected coordinates to the image bounds.

## Stop Justification
