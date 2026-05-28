# Research Direction

## Research Problem

The benchmark studies prior-free camera relocalization in a known scene using a feature-bearing geometric scene map. The goal is to improve pose estimation from query images while preserving the same evaluation protocol.

## Core Contribution

Work should remain in the sparse-to-dense visual relocalization family: select useful 3D scene landmarks, match query features to the scene map, estimate an initial pose, and refine pose using dense scene evidence.

## Approach Scope

Scientists may improve landmark scoring, detector training, feature matching, pose robustification, dense refinement, or feature-field distillation. They may modify implementation details as long as the system remains a pose-from-image relocalizer using the provided scene map and query feature observations.

## Out of Bounds

Do not replace the task with direct lookup of test poses, image-index retrieval against test labels, or training a generic regressor that bypasses the scene-map matching and pose-solving problem. Do not change the benchmark data generation or evaluation thresholds to obtain easier scores.
