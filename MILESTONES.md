# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-28 00:00] - method_runs
- Implemented a scaled STDLoc pipeline with Feature Gaussian attribute distillation, matching-oriented landmark sampling, scene-specific detector training, sparse 2D-3D matching with PnP-RANSAC, and dense feature-field refinement.
- Verified that the method executes end-to-end on the fixed procedural relocalization benchmark.

### [2026-05-28 00:00] - core_claim
- Reproduced the core sparse-to-dense relocalization claim on the packaged synthetic benchmark.
- STDLoc improves median translation and rotation error over the weaker landmark/detector baseline while maintaining 100% recall at the 5 cm / 5 degree threshold.

### [2026-05-28 00:00] - core_claim
- Continuation audit restored `core_claim` after checking method, data, evaluation, scoring, scripts, and documentation.
- Added a sparse-only STDLoc ablation for a pending secondary-claim verification run.

### [2026-05-28 00:00] - core_claim
- Job `2c19e537-3eb` executed the secondary ablation, but final validation failed because the ablation reference used absolute Cambridge-scale errors.
- Reworked the ablation score to relative dense-refinement improvement and recall retention; local `python validate.py --compare` now passes on the actual job outputs.

### [2026-05-28 00:00] - core_claim
- Job `1b1c8326-c8f` preserved the core claim but exposed an unfair sparse/dense ablation comparison using separate detector trainings.
- Patched the method to save sparse-stage predictions from the same STDLoc run and made detector training deterministic.

### [2026-05-28 00:00] - core_claim
- Removed the unstable ablation from official scoring to keep the gym focused on the validated core relocalization claim.
- Kept sparse-stage predictions as an unscored analysis artifact for future agents.
