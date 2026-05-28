# Overview

- **Paper ID:** 2503.19358
- **Title:** From Sparse to Dense: Camera Relocalization with Scene-Specific Detector from Feature Gaussian Splatting
- **Domain:** Computer Vision / Camera Relocalization
- **TL;DR:** STDLoc uses Feature Gaussian Splatting to estimate camera pose without a pose prior, then refines it through dense feature alignment.

## Short Summary

The paper addresses 6-DoF camera relocalization in known scenes. It augments Gaussian Splatting with local feature fields, samples matchable landmarks, trains a scene-specific detector from landmark projections, and uses sparse PnP followed by dense feature matching for pose refinement. The reported results improve median pose error and recall on 7-Scenes and Cambridge Landmarks.

## Key Results

- 7-Scenes average median error: 0.76 cm / 0.24 degrees, with 99.1% recall at 5 cm / 5 degrees.
- Cambridge Landmarks average median error: 10.1 cm / 0.14 degrees.
- Ablations show matching-oriented sampling and the scene-specific detector both improve sparse-stage recall.

## Reproduced Result

On the packaged scaled synthetic benchmark, STDLoc improves over the weaker detector/random-landmark baseline: 1.41 cm / 0.45 degrees / 97.5% recall at 5 cm / 5 degrees versus 2.13 cm / 0.71 degrees / 97.5% recall. The stricter 2 cm / 2 degree recall improves from 45.0% to 80.0%, and post-reproducer validation passes against the paper-scale reference values.
