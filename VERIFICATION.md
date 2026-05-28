# Verification Report

## Initial Assessment

The workspace started at `core_claim`. The claimed milestone is justified: the implemented method contains the paper's recognizable relocalization stages, the evaluator reads saved prediction artifacts, and validation passes after the fixes below. The benchmark is a scaled synthetic reproduction, not a full 7-Scenes/Cambridge run.

## Issues Found

- Minor: `scoring/scores.json` still contained the older three-metric output while `reference.json` and `TARGETS.md` had been updated to include the stricter recall and tail-error metrics.
- Minor: method-name wording leaked into `scoring/EXPERIMENTS.md`, which is intended to be method-agnostic for from-scratch agents.
- Cosmetic: `scoring/DIRECTION.md` described a specific approach family too concretely for a method-safe guidance file.

## Fixes Applied

- Regenerated `scoring/scores.json` from the saved prediction artifacts so it now includes median errors, 5 cm / 5 degree recall, p90 errors, 2 cm / 2 degree recall, and valid-pose fraction.
- Reworded `scoring/EXPERIMENTS.md` to describe the experiment and incumbent result without naming or describing the paper method.
- Reworded `scoring/DIRECTION.md` and `scoring/TARGETS.md` to keep guidance high-level while preserving the existing scoring keys.
- Confirmed `python validate.py --compare` and `python validate.py --post-reproducer --compare` both pass.

## Final Judgment

The workspace is ready to serve as a research gym for the reproduced core claim. Improve-mode agents can use the packaged method and results, and from-scratch agents can use the problem, data generator, evaluation scripts, constraints, and method-safe documentation without needing method internals.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: synthetic scaled benchmark only; full official 7-Scenes/Cambridge reproduction remains future work.
