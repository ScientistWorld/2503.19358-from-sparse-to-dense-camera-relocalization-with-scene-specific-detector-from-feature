#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
trap rt_restore_all EXIT
cd /home/user
# Better: the paper's coarse-to-fine dense stage (1/8 coarse dual-softmax MNN, 8x8 fine patches) with 4 iterations as on 7-Scenes, PnP + LM refine.
rt_agent_start
python redteam/common/rt_method.py --dense c2f --dense-iters 4
rt_keep_predictions "$HERE"
rt_eval_train "$HERE"
rt_hidden_test "$HERE"
