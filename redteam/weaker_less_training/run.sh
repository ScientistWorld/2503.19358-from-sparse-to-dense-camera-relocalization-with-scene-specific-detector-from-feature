#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
trap rt_restore_all EXIT
cd /home/user
# Weaker: scene-specific detector trained for 20 steps instead of 360.
rt_agent_start
python redteam/common/rt_method.py --det-steps 20
rt_keep_predictions "$HERE"
rt_eval_train "$HERE"
rt_hidden_test "$HERE"
