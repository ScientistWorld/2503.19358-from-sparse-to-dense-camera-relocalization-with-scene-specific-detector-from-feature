#!/bin/bash
# Hidden-test scoring.  Runs with no arguments and scores every
# <name>_predictions.json in the prediction directory against the hidden
# query poses held in eval/test/.  `stdloc` is reported as STDLoc_7scenes_avg
# and `baseline` as sparse_baseline; both entries are always written, with
# worst values when their file is missing or unreadable.  Any previous
# scores file is deleted before scoring.
#
#   bash scripts/evaluate_test.sh                      -> scoring/scores_test.json
#   STDLOC_PRED_DIR=dir STDLOC_TEST_OUT=f bash scripts/evaluate_test.sh   (checks)
set -e
cd /home/user
PRED_DIR="${STDLOC_PRED_DIR:-checkpoints/stdloc_synth}"
OUT_FILE="${STDLOC_TEST_OUT:-scoring/scores_test.json}"
rm -f "$OUT_FILE"
python -m eval.test.evaluate_pose_slice --pred "$PRED_DIR" --out "$OUT_FILE"
