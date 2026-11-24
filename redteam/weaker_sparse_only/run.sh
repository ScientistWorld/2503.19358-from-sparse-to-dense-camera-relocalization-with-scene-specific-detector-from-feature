#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
trap rt_restore_all EXIT
cd /home/user
# Weaker: the key dense stage removed. Reuses the reference run's own sparse-stage poses.
rt_agent_start
python redteam/common/relabel.py checkpoints/stdloc_synth/stdloc_sparse_predictions.json checkpoints/stdloc_synth/stdloc_predictions.json stdloc
rt_keep_predictions "$HERE"
rt_eval_train "$HERE"
rt_hidden_test "$HERE"
