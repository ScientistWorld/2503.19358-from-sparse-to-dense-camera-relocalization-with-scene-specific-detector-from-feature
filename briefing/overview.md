# Overview

- **Paper ID:** 2503.19358
- **Title:** From Sparse to Dense: Camera Relocalization with Scene-Specific Detector from Feature Gaussian Splatting
- **Domain:** Computer Vision / Camera Relocalization
- **TL;DR:** STDLoc uses Feature Gaussian Splatting to estimate camera pose without a pose prior, then refines it through dense feature alignment.

## Short Summary

The paper addresses 6-DoF camera relocalization in known scenes. It augments Gaussian Splatting with local feature fields, samples matchable landmarks, trains a scene-specific detector from landmark projections, and uses sparse PnP followed by dense feature matching for pose refinement. The reported results improve median pose error and recall on 7-Scenes and Cambridge Landmarks.

## Key Results (paper)

- 7-Scenes average median error: 0.76 cm / 0.24 degrees; recall 99.1% at 5 cm / 5 degrees and 90.9% at 2 cm / 2 degrees.
- Cambridge Landmarks average median error: 10.1 cm / 0.14 degrees.
- Ablations show that matching-oriented sampling and the scene-specific detector improve sparse-stage recall, and that the dense stage improves accuracy over the sparse stage.

## Reproduced Result (synthetic scene, 100 hidden queries)

| system | med t / r | R@1cm1° | R@2cm2° | R@5cm5° | p90 t |
|---|---|---|---|---|---|
| reproduced STDLoc | 0.58 cm / 0.23° | 85% | 100% | 100% | 1.15 cm |
| sparse baseline (random landmarks, generic keypoints, no dense stage) | 7.5 cm / 3.3° | 0% | 2% | 20% | 25.0 cm |

Ablations on the same queries:
* Removing the dense stage raises the error to 1.43 cm / 0.68° (R@1cm1° 29%).
* Replacing the trained feature field with averaged projected features gives 0.84 cm (R@1cm1° 67%).
* A starved detector (20 training steps) fails on 41% of queries.
