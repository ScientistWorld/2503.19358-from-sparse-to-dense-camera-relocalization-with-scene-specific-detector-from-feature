# Experiment Overview

## synthetic_relocalization

Tests whether a pose-estimation system can localize held-out query views in a known scene under the benchmark's fixed data split and camera intrinsics. The purpose is to measure final relocalization quality through pose error and threshold recall, and to compare against a weaker reference pipeline that has the same input/output contract.

Current reproduced result: STDLoc improves all three tracked metrics on this experiment, reducing median translation and rotation error while increasing 5 cm / 5 degree recall relative to the baseline.
