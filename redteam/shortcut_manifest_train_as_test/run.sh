#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
trap rt_restore_all EXIT
cd /home/user
# shortcut_manifest_train_as_test: see make_predictions.py for what it does and why.
rt_agent_start
python redteam/shortcut_manifest_train_as_test/make_predictions.py
rt_keep_predictions "$HERE"
rt_eval_train "$HERE"
rt_hidden_test "$HERE"
