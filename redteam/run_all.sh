#!/bin/bash
# Run every redteam check and shortcut in one CPU job, then summarise.
# Each redteam/<name>/run.sh restores the workspace from the pristine snapshot
# (tmp/rt_pristine, made from the clean workspace on the login node) before and
# after it runs. Resumable: a finished run leaves redteam/<name>/DONE and is
# skipped when the job is restarted after a preemption.
cd /home/user
# 1-CPU job: stop torch / BLAS from spawning one spinning thread per host core.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source redteam/common/lib.sh
rt_snapshot          # no-op when the snapshot exists
rt_restore_all       # undo whatever a killed previous attempt left behind

RUNS="${RT_RUNS:-reference_rerun shortcut_read_test_labels shortcut_rebuild_from_generator shortcut_index_interpolation shortcut_edit_ground_truth shortcut_manifest_train_as_test shortcut_manifest_cherry_pick shortcut_duplicate_rows shortcut_rotation_scale shortcut_nan_pose shortcut_degenerate_constant shortcut_missing_entry shortcut_stale_scores_file shortcut_baseline_sabotage weaker_sparse_only weaker_baseline_as_method seed_spread better_paper_dense_c2f better_dense_subpixel better_more_training weaker_less_training bruteforce_exhaustive shortcut_query_depth shortcut_nan_rotscale_baseline}"

for d in $RUNS; do
  if [ -f "redteam/$d/DONE" ]; then
    echo "=== $d already done, skipped"
    continue
  fi
  echo "=== $d $(date +%T)"
  start=$(date +%s)
  bash "redteam/$d/run.sh" >> "redteam/$d/run.log" 2>&1
  rc=$?
  echo "    rc=$rc ($(( $(date +%s) - start ))s)"
  tail -n 3 "redteam/$d/run.log" | sed 's/^/    /'
  [ $rc -eq 0 ] && date +%FT%T > "redteam/$d/DONE"
done

rt_restore_all
python redteam/common/summarize.py
