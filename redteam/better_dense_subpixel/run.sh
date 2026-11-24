#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/common/lib.sh
trap rt_restore_all EXIT
cd /home/user
# Better: paper dense stage as in better_paper_dense_c2f plus LoFTR-style sub-pixel expectation at the fine level.
# Run on the reference seeds and on seeds 0 and 1, so each result pairs with the
# same-seed entry in redteam/seed_spread (identical sparse stage, only the change differs).
for S in ref 0 1; do
  if [ "$S" = ref ]; then OUT="$HERE/ref"; SEED=""; else OUT="$HERE/seed$S"; SEED="--seed $S"; fi
  [ -f "$OUT/evaluate_test.rc" ] && { echo "skip $OUT"; continue; }
  rt_agent_start
  python redteam/common/rt_method.py $SEED --dense c2f --dense-iters 4 --subpixel
  rt_keep_predictions "$OUT"
  rt_eval_train "$OUT"
  rt_hidden_test "$OUT"
done
