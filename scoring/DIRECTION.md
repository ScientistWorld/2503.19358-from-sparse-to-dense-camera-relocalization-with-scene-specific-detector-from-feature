# Research Direction

## Research Problem

The benchmark studies prior-free camera relocalization in a known scene using a feature-bearing geometric scene map. The goal is to improve pose estimation from query images while preserving the same evaluation protocol.

## Core Contribution

Work should remain in the visual relocalization family: estimate a 6-DoF query pose in a known scene from image evidence and the provided scene observations, without using a pose prior or test-label lookup.

## Approach Scope

Scientists may improve any part of the pose-estimation pipeline as long as the system remains a pose-from-image relocalizer using only the provided benchmark data and the standard prediction format.

## Out of Bounds

Do not replace the task with direct lookup of test poses, image-index retrieval against test labels, or training a generic regressor that bypasses the scene-map matching and pose-solving problem. Do not change the benchmark data generation or evaluation thresholds to obtain easier scores.
