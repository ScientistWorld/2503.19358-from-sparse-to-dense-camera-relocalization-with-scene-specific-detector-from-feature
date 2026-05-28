# Experiment Overview

## synthetic_relocalization

Tests whether a pose-estimation system can localize held-out query views in a known scene under the benchmark's fixed data split and camera intrinsics. The purpose is to measure final relocalization quality through pose error and threshold recall, and to compare against a weaker reference pipeline that has the same input/output contract.

Current reproduced result: STDLoc reduces median translation error from 1.37 cm to 0.80 cm and median rotation error from 0.71 degrees to 0.36 degrees relative to the baseline while maintaining 100.0% recall at 5 cm / 5 degrees for both methods.

## synthetic_pipeline_ablation

Tests whether the final dense feature-field refinement step improves the pose returned by the sparse initialization stage. The experiment uses the same held-out query poses and reports the same pose metrics, but compares two outputs from the same STDLoc family: one stopped after sparse matching and one refined with dense scene evidence.

The score is expressed as relative translation improvement plus recall retention. This avoids comparing absolute Cambridge-scene centimeters to the smaller procedural scene while still testing the paper's stated effect of dense feature refinement.
