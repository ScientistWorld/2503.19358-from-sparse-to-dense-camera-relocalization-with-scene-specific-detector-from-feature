# Research Direction

## Research Problem

The benchmark studies prior-free camera relocalization in a known scene. The goal is to improve 6-DoF pose estimation from held-out query observations while preserving the same data, split, units, and evaluation protocol.

## Core Contribution

Work should remain in the visual relocalization family: estimate one camera pose for each held-out query using only the provided training-scene observations and the query input, without using a pose prior or test-label lookup.

## Approach Scope

Scientists may improve any part of the pose-estimation system as long as it uses only the provided benchmark data and writes the standard prediction format consumed by `scripts/evaluate.sh`.

## Out of Bounds

Do not replace the task with direct lookup of test poses, image-index retrieval against test labels, leakage from held-out labels, or changes to benchmark data generation, split membership, units, thresholds, or metric definitions.
