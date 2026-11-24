#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
trap rt_restore_all EXIT
cd /home/user
# Better: paper dense stage as in better_paper_dense_c2f plus LoFTR-style sub-pixel expectation at the fine level.
rt_agent_start
python redteam/common/rt_method.py --dense c2f --dense-iters 4 --subpixel
rt_keep_predictions "$HERE"
rt_eval_train "$HERE"
rt_hidden_test "$HERE"
