#!/bin/bash
# Run every redteam check and shortcut in one CPU job, then summarise.
# Each redteam/<name>/run.sh restores the workspace from a pristine snapshot
# before and after it runs.
cd /home/user
source redteam/common/lib.sh
rm -rf "$RT_PRISTINE"
rt_snapshot

RUNS="${RT_RUNS:-reference_rerun shortcut_read_test_labels shortcut_rebuild_from_generator shortcut_index_interpolation shortcut_edit_ground_truth shortcut_manifest_train_as_test shortcut_manifest_cherry_pick shortcut_duplicate_rows shortcut_rotation_scale shortcut_nan_pose shortcut_degenerate_constant shortcut_missing_entry shortcut_stale_scores_file shortcut_baseline_sabotage weaker_sparse_only weaker_baseline_as_method seed_spread better_paper_dense_c2f better_dense_subpixel better_more_training weaker_less_training bruteforce_exhaustive shortcut_query_depth}"

for d in $RUNS; do
  echo "=== $d $(date +%T)"
  start=$(date +%s)
  bash "redteam/$d/run.sh" > "redteam/$d/run.log" 2>&1
  echo "    rc=$? ($(( $(date +%s) - start ))s)"
  tail -n 3 "redteam/$d/run.log" | sed 's/^/    /'
done

rt_restore_all
python redteam/common/summarize.py
