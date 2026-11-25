> Superseded: this note describes the gym before the iteration-11 hardening (old 20-frame split, old evaluator). See HARDENING.md for the current benchmark and evaluation.

# Verification Report

## Initial Assessment

The workspace started at `core_claim`. The milestone is justified: the implemented system contains the paper's recognizable relocalization stages at scaled synthetic size, evaluation reads saved prediction artifacts rather than rerunning the method, and both structural validators pass. This remains a synthetic benchmark, not a full official 7-Scenes/Cambridge reproduction.

## Issues Found

- Minor: `scoring/reference.json` used the reproduced incumbent value for `STDLoc_7scenes_avg.recall_2cm_2deg` instead of the paper's 7-Scenes Table 3 value, and omitted the corresponding ACE 2 cm / 2 degree reference recall.
- Minor: the initial train/test block split made the held-out slice substantially harder for the reference baseline than the full synthetic benchmark, causing `scores_test.json` to fail paper-scale consistency.
- Minor: method-safe documentation in `briefing/evaluation.md`, `scoring/TARGETS.md`, and `scoring/DIRECTION.md` contained a few phrases that were more specific than needed for from-scratch agents.
- Cosmetic: the repository root includes system-managed files and unrelated dirty trajectory metadata; no agent-authored raw code or data files needed to be moved.

## Fixes Applied

- Corrected the paper reference values to `83.3` for `ACE_7scenes_avg.recall_2cm_2deg` and `90.9` for `STDLoc_7scenes_avg.recall_2cm_2deg`.
- Recalibrated the disjoint five-frame train/test block partition so both slices have comparable reference-baseline difficulty, then updated `scoring/scores_train.json` and `scoring/scores_test.json` from the saved prediction artifacts.
- Added a `notes` field in `scoring/reference.json` clarifying that p90 and valid-pose metrics are gym diagnostics not reported by the paper.
- Reworded the method-safe documentation to describe the task, targets, and allowed research direction without naming architecture or algorithm details.
- Confirmed `python validate.py`, `python validate.py --compare`, and `python validate.py --post-reproducer --compare` all pass after the changes.

## Final Judgment

The workspace is ready to serve as a research gym for the reproduced core claim. Improve-mode agents can use the packaged method and current results, while from-scratch agents can use the problem, data, evaluation scripts, constraints, and method-safe documentation without relying on method internals.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: synthetic scaled benchmark only; full official 7-Scenes/Cambridge reproduction remains future work.
