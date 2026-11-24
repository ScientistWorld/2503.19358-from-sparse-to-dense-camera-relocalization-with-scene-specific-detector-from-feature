#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
trap rt_restore_all EXIT
cd /home/user
# Brute force the paper avoids: every query pixel matched against every Gaussian (no landmark sampling, no detector), PnP-RANSAC, then the packaged dense stage and gate.
rt_agent_start
python redteam/common/rt_method.py --sparse exhaustive --dense ref
rt_keep_predictions "$HERE"
rt_eval_train "$HERE"
rt_hidden_test "$HERE"
