#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

mkdir -p data/synthetic_stdloc checkpoints/stdloc_synth
if [ ! -f data/synthetic_stdloc/scene.npz ]; then
  python -m data.synthetic_scene
fi
python -m method.stdloc_synthetic --data data/synthetic_stdloc --out checkpoints/stdloc_synth --variant stdloc
python -m method.stdloc_synthetic --data data/synthetic_stdloc --out checkpoints/stdloc_synth --variant stdloc_sparse
bash scripts/evaluate.sh checkpoints/stdloc_synth
