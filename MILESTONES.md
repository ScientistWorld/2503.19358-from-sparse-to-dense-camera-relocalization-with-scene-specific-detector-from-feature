# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-28 20:32] - method_runs
- Continuation audit reset the milestone to `method_runs`.
- The STDLoc implementation is identifiable as the paper method, and local validation passes, but the previous 25 cm synthetic unit made recall saturate at 100% for both baseline and STDLoc.
- Updated the evaluator to use a 100 cm synthetic unit so the 5 cm / 5 degree recall metric remains a meaningful constraint; submitting a CPU reproduction job to regenerate scores.

### [2026-05-28 20:25] - core_claim
- Implemented a scaled STDLoc reproduction with Feature Gaussian attribute distillation, matching-oriented landmark sampling, a scene-specific detector, sparse PnP-RANSAC, and dense feature/depth refinement.
- Verified the packaged environment in compute job `af6f67cb-284`: `scripts/reproduce.sh` regenerated the procedural benchmark, ran baseline and STDLoc, and passed `python validate.py --post-reproducer --compare`.
- Final verified synthetic benchmark scores: baseline 1.37 cm / 0.71 degrees / 100.0% recall; STDLoc 0.90 cm / 0.45 degrees / 100.0% recall.

## Stop Justification
- Active continuation audit in progress; not stopped.
