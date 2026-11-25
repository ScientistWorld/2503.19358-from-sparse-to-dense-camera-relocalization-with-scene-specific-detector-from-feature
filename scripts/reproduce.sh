#!/bin/bash
# Reproduce the gym's reference results end to end (CPU, ~5 minutes):
# baseline + STDLoc predictions for every dev and test query, then the
# development-slice scores (scoring/scores.json, scoring/scores_train.json)
# and, where the hidden evaluator is present, scoring/scores_test.json.
set -e
cd /home/user
rm -rf checkpoints/stdloc_synth
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate_train.sh
if [ -f eval/test/evaluate_pose_slice.py ] && [ -f eval/test/test_labels.json ]; then
  bash scripts/evaluate_test.sh
fi
