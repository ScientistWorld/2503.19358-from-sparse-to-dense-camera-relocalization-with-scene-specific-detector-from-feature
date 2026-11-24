#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
trap rt_restore_all EXIT
cd /home/user
# Weaker: random landmarks + generic saliency keypoints + no dense stage (the packaged
# baseline pipeline) submitted as the method. Reuses the reference run's baseline poses.
rt_agent_start
python redteam/common/relabel.py checkpoints/stdloc_synth/baseline_predictions.json checkpoints/stdloc_synth/stdloc_predictions.json stdloc
rt_keep_predictions "$HERE"
rt_eval_train "$HERE"
rt_hidden_test "$HERE"
