> Superseded: this note describes the gym before the iteration-11 hardening (old 20-frame split, old evaluator). See HARDENING.md for the current benchmark and evaluation.

# Design Notes

Checked the existing train/test evaluation split for STDLoc synthetic relocalization. The first pass already evaluated method prediction artifacts rather than rerunning the method, wrote separate train/test score files, and kept train/test evaluator modules independent.

Changes made:

- Replaced adjacent even/odd frame splitting with five-frame trajectory blocks: train scores blocks 0, 2, 4, and 6 from the synthetic test pool, while test scores blocks 1, 3, 5, and 7. This keeps both slices at 20 frames but makes the held-out slice less vulnerable to shortcuts that interpolate from immediately adjacent visible frames.
- Made unregistered prediction artifacts score by default in both train and test. Known `baseline` and `stdloc` variants are still mapped to the reference method names, but future method files are no longer silently skipped unless `STDLOC_REGISTERED_ONLY=1` is set.
- Added `p90_rotation_deg` and `valid_pose_fraction` to both evaluators and to `scoring/reference.json`. The existing `p90_translation_cm` and strict `recall_2cm_2deg` now have a rotation-tail and output-coverage counterpart, making median-only and dropped-pose shortcuts easier to detect.
- Added missing `description` fields for the original nonzero scoring metrics in `scoring/reference.json`.

Checks performed:

- `bash -n scripts/evaluate_train.sh`
- `bash -n scripts/evaluate_test.sh`
- `python -m json.tool scoring/reference.json`
- `python -m py_compile eval/train/evaluate_pose_slice.py eval/test/evaluate_pose_slice.py`
- Grepped for train/test cross-imports, copy-paste output-path mistakes, and paper-agreement metric names.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` files exist.

Runtime concerns for the next iteration:

- The login-node Python environment did not have NumPy installed, so I did not execute evaluator runtime paths or produce new scores. The runner should verify the new block split remains balanced in difficulty for the current reproduction.
- `valid_pose_fraction` may saturate at 1.0 for normal methods, but it is included as a guardrail against null-pose artifacts rather than as a primary benefit metric.
- The split still uses the same synthetic scene and fixed test pool. It is stronger than adjacent alternating frames, but it is not a true cross-scene or illumination/texture OOD split.
