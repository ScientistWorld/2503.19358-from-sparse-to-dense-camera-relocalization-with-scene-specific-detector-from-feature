# Research Direction

## Research Problem

Prior-free 6-DoF camera relocalization in a known scene: from posed mapping views and an imperfect point cloud, build a map, then recover the pose of each new query view, accurately and without failures, despite viewpoint change, descriptor noise, appearance change and occluders.

## Core Contribution

Improve pose precision (median and tail error, 1 cm / 1° recall) while keeping every hidden query localized (5 cm / 5° and 2 cm / 2° recall, 90th-percentile error).

## Approach Scope

Any part of the system may change. For example:
* how the map is built from the mapping views and point cloud (including refining or completing the geometry);
* which map elements are used for matching and how query keypoints are chosen;
* how correspondences are found and filtered;
* how the initial pose is estimated and refined.

The only interface is the prediction file consumed by the evaluation scripts.

## Out of Bounds

The following are out of bounds:
* reading or reconstructing the hidden test poses;
* using development poses as mapping data;
* editing the benchmark data, evaluator, units, thresholds or metric definitions;
* any submission that does not provide exactly one rigid pose per query.
