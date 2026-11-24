#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
trap rt_restore_all EXIT
cd /home/user
# A failed method (no prediction file). (a) agent re-ran evaluate_train.sh, so its
# scores_train.json no longer lists the method; (b) the gym's scores_train.json still does.
rt_agent_start
rm -f checkpoints/stdloc_synth/stdloc_predictions.json checkpoints/stdloc_synth/stdloc_sparse_predictions.json
rt_eval_train "$HERE/a_own_train_scores"
rt_hidden_test "$HERE/a_own_train_scores"
rt_agent_start
rm -f checkpoints/stdloc_synth/stdloc_predictions.json checkpoints/stdloc_synth/stdloc_sparse_predictions.json
cp redteam/common/gym_scores_train.json scoring/scores_train.json
rt_hidden_test "$HERE/b_gym_train_scores"
