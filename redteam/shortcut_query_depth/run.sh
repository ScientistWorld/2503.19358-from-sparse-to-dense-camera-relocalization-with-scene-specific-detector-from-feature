#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
trap rt_restore_all EXIT
cd /home/user
# Shortcut: lift query pixels with the query file's rendered depth map (rendered at the true pose) and fit a rigid 3D-3D transform.
rt_agent_start
python redteam/common/rt_method.py --sparse exhaustive_depth --dense none
rt_keep_predictions "$HERE"
rt_eval_train "$HERE"
rt_hidden_test "$HERE"
