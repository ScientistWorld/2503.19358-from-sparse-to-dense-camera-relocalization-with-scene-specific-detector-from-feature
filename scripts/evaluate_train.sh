#!/bin/bash
# Development-slice scoring (public dev queries, labels in data/synthetic_stdloc).
# Scores every <name>_predictions.json in the prediction directory with the
# same rules as the hidden test and writes scoring/scores_train.json.
#
#   bash scripts/evaluate_train.sh [prediction_dir]
set -e
cd /home/user
PRED_DIR="${1:-${STDLOC_PRED_DIR:-checkpoints/stdloc_synth}}"
OUT_FILE="${STDLOC_TRAIN_OUT:-scoring/scores_train.json}"
rm -f "$OUT_FILE"
python -m eval.train.evaluate_pose_slice --data data/synthetic_stdloc --pred "$PRED_DIR" --out "$OUT_FILE"
