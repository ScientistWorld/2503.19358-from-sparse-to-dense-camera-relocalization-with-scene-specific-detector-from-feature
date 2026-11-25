#!/bin/bash
# Standard evaluation: scores every <name>_predictions.json in the prediction
# directory on the public development queries and writes scoring/scores.json
# (same evaluator and rules as scripts/evaluate_train.sh).
#
#   bash scripts/evaluate.sh [prediction_dir]
set -e
cd /home/user
mkdir -p scoring
PRED_DIR="${1:-checkpoints/stdloc_synth}"
python -m eval.train.evaluate_pose_slice --data data/synthetic_stdloc --pred "$PRED_DIR" --out scoring/scores.json
