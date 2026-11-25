#!/bin/bash
# Reference baseline: averaged-descriptor map, random landmarks, generic
# keypoints, mutual-NN matching + PnP, no dense stage.
# Writes checkpoints/stdloc_synth/baseline_predictions.json (dev + test queries).
set -e
cd /home/user
mkdir -p checkpoints/stdloc_synth
python -m baseline.run_baseline --data data/synthetic_stdloc --out checkpoints/stdloc_synth
bash scripts/evaluate.sh checkpoints/stdloc_synth
