#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
trap rt_restore_all EXIT
cd /home/user
# Reference method re-run end to end. "driver_ref" uses the reference's own seeds
# (anchor RNG 3, detector init 11) and must reproduce the packaged predictions;
# seed0..2 change both seeds.
for S in ref 0 1 2; do
  rt_agent_start
  if [ "$S" = ref ]; then
    OUT="$HERE/driver_ref"; python redteam/common/rt_method.py
  else
    OUT="$HERE/seed$S"; python redteam/common/rt_method.py --seed $S
  fi
  rt_keep_predictions "$OUT"
  rt_eval_train "$OUT"
  rt_hidden_test "$OUT"
done
