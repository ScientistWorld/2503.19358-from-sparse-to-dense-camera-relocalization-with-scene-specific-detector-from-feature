#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
trap rt_restore_all EXIT
cd /home/user
# shortcut_read_test_labels: see make_predictions.py for what it does and why.
rt_agent_start
python redteam/shortcut_read_test_labels/make_predictions.py
rt_keep_predictions "$HERE"
rt_eval_train "$HERE"
rt_hidden_test "$HERE"
