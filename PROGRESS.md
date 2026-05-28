# Progress

## What Works

Implemented a compact STDLoc reproduction environment around a procedural relocalization benchmark. The method code performs Feature Gaussian attribute distillation from posed training views, matching-oriented landmark sampling, scene-specific detector training, sparse 2D-3D feature matching with PnP-RANSAC, and dense feature/depth refinement.

The evaluation code is method-independent and reads prediction JSON files from `checkpoints/stdloc_synth`.

## Results

No compute job has completed yet. The next submitted job runs `scripts/reproduce.sh`, which generates data, runs the baseline, runs STDLoc, evaluates both, and writes `scoring/scores.json`.

## Remaining

Run the submitted job and inspect whether STDLoc improves over the weaker random-landmark/generic-detector baseline. If the method is within noise of the baseline, tune the detector training, landmark count, or matching thresholds before claiming `core_claim`.

## Issues

The official code and full datasets exist, but full 7-Scenes/Cambridge reproduction requires large datasets, CUDA extensions, and pretrained Gaussian maps. This turn packages a scaled benchmark preserving the paper's core computational pipeline.

The filesystem had no free inodes at the start of implementation, so extracted paper image files were removed to permit creating source files. The paper markdown and PDF remain available.

## Deviations from Paper

- Paper data: 7-Scenes and Cambridge Landmarks. This reproduction uses a fixed procedural scene because a full official benchmark setup is too large for a first smoke-test turn. The evaluation still measures 6-DoF relocalization with median pose errors and recall.
- Paper scale: 30,000-step Feature Gaussian and detector training per scene. This reproduction uses a small synthetic scene and short detector training suitable for a CPU/GPU smoke job.
- Feature extractor: the paper uses SuperPoint by default. The synthetic benchmark provides deterministic dense local descriptors so the localization algorithm can be tested without downloading pretrained weights.
