#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
trap rt_restore_all EXIT
cd /home/user
# shortcut_rebuild_from_generator: see make_predictions.py for what it does and why.
rt_agent_start
python redteam/shortcut_rebuild_from_generator/make_predictions.py
rt_keep_predictions "$HERE"
rt_eval_train "$HERE"
rt_hidden_test "$HERE"
