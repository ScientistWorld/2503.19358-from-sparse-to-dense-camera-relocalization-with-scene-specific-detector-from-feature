# Experiment Overview

## synthetic_relocalization

Tests whether a pose-estimation system can localize held-out query views in a known scene under the benchmark's fixed data split and camera intrinsics. The purpose is to measure final relocalization quality through pose error and threshold recall, and to compare against a weaker reference pipeline that has the same input/output contract.

Current reproduced result: STDLoc reduces median translation error from 1.37 cm to 0.81 cm and median rotation error from 0.71 degrees to 0.43 degrees relative to the baseline while maintaining 100.0% recall at 5 cm / 5 degrees for both methods.
