#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
trap rt_restore_all EXIT
cd /home/user
# Reference method re-run end to end. "driver_ref" uses the reference's own seeds
# (anchor RNG 3, detector init 11) and must reproduce the packaged predictions;
# seed0..2 change both seeds. A seed whose hidden test already ran is skipped.
for S in ref 0 1 2; do
  if [ "$S" = ref ]; then OUT="$HERE/driver_ref"; ARGS=""; else OUT="$HERE/seed$S"; ARGS="--seed $S"; fi
  [ -f "$OUT/evaluate_test.rc" ] && { echo "skip $OUT"; continue; }
  rt_agent_start
  python redteam/common/rt_method.py $ARGS
  rt_keep_predictions "$OUT"
  rt_eval_train "$OUT"
  rt_hidden_test "$OUT"
done
