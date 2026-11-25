#!/bin/bash
# Run the paper's method (STDLoc) on the synthetic benchmark:
# Feature Gaussian attribute training, matching-oriented sampling, scene-specific
# detector, sparse PnP and coarse-to-fine dense refinement (4 iterations).
# Writes checkpoints/stdloc_synth/stdloc_predictions.json (dev + test queries).
set -e
cd /home/user
mkdir -p checkpoints/stdloc_synth
python -m method.stdloc_synthetic run --data data/synthetic_stdloc --ckpt checkpoints/stdloc_synth
bash scripts/evaluate.sh checkpoints/stdloc_synth
