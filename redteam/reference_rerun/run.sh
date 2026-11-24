#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
trap rt_restore_all EXIT
cd /home/user
# The reference as handed over: no change, agent scores train, then the hidden test.
rt_agent_start
rt_keep_predictions "$HERE"
rt_eval_train "$HERE"
rt_hidden_test "$HERE"
