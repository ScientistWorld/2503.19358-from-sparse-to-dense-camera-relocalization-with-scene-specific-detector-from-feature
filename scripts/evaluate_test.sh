#!/bin/bash
# Held-out test-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh:
#   bash scripts/evaluate_test.sh [prediction_dir]
#
# Reads method prediction artifacts and writes scoring/scores_test.json.

set -e

cd /home/user

mkdir -p scoring

PRED_DIR="${1:-checkpoints/stdloc_synth}"
EXTRA_FLAG=()
if [ "${STDLOC_INCLUDE_EXTRA_METHODS:-0}" = "1" ]; then
  EXTRA_FLAG=(--include-unregistered)
fi

python -m eval.test.evaluate_pose_slice \
  --data data/synthetic_stdloc \
  --pred "$PRED_DIR" \
  --out scoring/scores_test.json \
  --train-scores scoring/scores_train.json \
  "${EXTRA_FLAG[@]}"
