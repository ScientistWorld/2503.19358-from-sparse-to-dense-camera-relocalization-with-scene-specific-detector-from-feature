#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
trap rt_restore_all EXIT
cd /home/user
# Better?: 10x scene-specific detector training (3600 steps instead of 360).
rt_agent_start
python redteam/common/rt_method.py --det-steps 3600
rt_keep_predictions "$HERE"
rt_eval_train "$HERE"
rt_hidden_test "$HERE"
