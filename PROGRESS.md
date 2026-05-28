# Progress

## What Works

Implemented a compact STDLoc reproduction environment around a procedural relocalization benchmark. The method code performs Feature Gaussian attribute distillation from posed training views, matching-oriented landmark sampling, scene-specific detector training, sparse 2D-3D feature matching with PnP-RANSAC, and dense feature/depth refinement.

The evaluation code is method-independent and reads prediction JSON files from `checkpoints/stdloc_synth`.

## Audit

Continued from a previous workspace at reset milestone `none`. The implementation is a scaled reproduction rather than a generic surrogate: the paper's distinct computational stages are present in `method/stdloc_synthetic.py`. The evaluator does not import from `method/` and scores saved prediction artifacts.

One scoring issue was found and fixed: `scoring/reference.json` previously mixed synthetic reproduction labels with paper-style values. It now contains only paper-reported 7-Scenes reference numbers for the closest comparison, while `scores.json` is produced only from actual runs.

## Results

Job `56573bf7-ebb` generated the synthetic scene and completed the baseline branch before the STDLoc branch crashed during detector target construction. The baseline was intentionally weak and non-trivial: it scored 1081.17 cm median translation error, 90.00 degrees median rotation error, and 0.0% 5 cm / 5 degree recall.

The crash was an out-of-bounds detector supervision index caused by rounding a valid projected coordinate at the right or bottom image edge. The detector target construction now clamps rounded pixel indices.

Job `261c28a4-797` completed end-to-end, establishing `method_runs`, but the result did not support the core claim. Baseline: 1081.17 cm / 90.00 degrees / 0.0% recall. STDLoc: 1010.71 cm / 90.01 degrees / 0.0% recall. The method ran, but the synthetic protocol and descriptor matching produced unusable poses.

Job `321fdbd8-866` reran with interleaved views and mutual matching, but scores remained failed: baseline 1083.22 cm / 90.00 degrees / 0.0% recall and STDLoc 1020.38 cm / 90.01 degrees / 0.0% recall. The persistent 90 degree rotation error exposed a synthetic-data bug: the camera `look_at` routine used the wrong y-axis cross-product order and produced reflection matrices rather than proper rotations. The next run regenerates data with right-handed camera rotations.

## Remaining

Rerun the smoke job after fixing the camera handedness bug. The next run should test the same STDLoc pipeline on proper SE(3) camera poses.

## Issues

The official code and full datasets exist, but full 7-Scenes/Cambridge reproduction requires large datasets, CUDA extensions, and pretrained Gaussian maps. This turn packages a scaled benchmark preserving the paper's core computational pipeline.

The filesystem had no free inodes at the start of implementation, so extracted paper image files were removed to permit creating source files. The paper markdown and PDF remain available.

## Deviations from Paper

- Paper data: 7-Scenes and Cambridge Landmarks. This reproduction uses a fixed procedural scene because a full official benchmark setup is too large for a first smoke-test turn. The evaluation still measures 6-DoF relocalization with median pose errors and recall.
- Paper scale: 30,000-step Feature Gaussian and detector training per scene. This reproduction uses a small synthetic scene and short detector training suitable for a CPU/GPU smoke job.
- Feature extractor: the paper uses SuperPoint by default. The synthetic benchmark provides deterministic dense local descriptors so the localization algorithm can be tested without downloading pretrained weights.
- Dataset split: the synthetic benchmark uses interleaved train/test views around the camera path so the map is trained with whole-scene coverage while test poses remain held out.
