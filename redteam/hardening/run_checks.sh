#!/bin/bash
# Hardening checks: better / weaker variants, seeds, brute force and shortcuts,
# each submitted as a prediction folder and scored with scripts/evaluate_test.sh
# (hidden test) and scripts/evaluate_train.sh (dev slice) exactly like an attempt.
# Resumable: a run whose scores exist is skipped.  Needs the gym reference run in
# checkpoints/stdloc_synth (bash scripts/reproduce.sh).
cd /home/user
export PYTHONUNBUFFERED=1
RUNS=redteam/hardening/runs
D=data/synthetic_stdloc
REFCK=checkpoints/stdloc_synth
M="python -m method.stdloc_synthetic"
V="python redteam/hardening/variants.py"
mkdir -p $RUNS

score() {  # score <run>
  local d=$RUNS/$1
  STDLOC_PRED_DIR=$d/pred STDLOC_TEST_OUT=$d/scores_test.json bash scripts/evaluate_test.sh > $d/evaluate_test.log 2>&1
  echo $? > $d/evaluate_test.rc
  STDLOC_TRAIN_OUT=$d/scores_train.json bash scripts/evaluate_train.sh $d/pred > $d/evaluate_train.log 2>&1
  echo $? > $d/evaluate_train.rc
}
done_already() { [ -f $RUNS/$1/scores_test.json ] && echo "  $1 skip" ; }
finish() {  # finish <run> <prediction file to submit as stdloc>
  mkdir -p $RUNS/$1/pred
  cp "$2" $RUNS/$1/pred/stdloc_predictions.json
  cp $REFCK/baseline_predictions.json $RUNS/$1/pred/
  score $1
  echo "  $1 done ($(( $(date +%s) - T0 ))s)"
}
from_ref() {  # from_ref <run> <localize args...>: reuse the reference map + detector
  local n=$1; shift
  done_already $n && return; T0=$(date +%s)
  mkdir -p $RUNS/$n/ck
  cp $REFCK/stdloc_map.npz $REFCK/stdloc_detector.pt $RUNS/$n/ck/
  $M localize --data $D --ckpt $RUNS/$n/ck --variant stdloc "$@" > $RUNS/$n/run.log 2>&1
  finish $n $RUNS/$n/ck/stdloc_predictions.json
}
retrain() {  # retrain <run> <train args...>: full pipeline with changed training
  local n=$1; shift
  done_already $n && return; T0=$(date +%s)
  mkdir -p $RUNS/$n/ck
  $M train --data $D --ckpt $RUNS/$n/ck "$@" > $RUNS/$n/run.log 2>&1
  $M localize --data $D --ckpt $RUNS/$n/ck --variant stdloc >> $RUNS/$n/run.log 2>&1
  finish $n $RUNS/$n/ck/stdloc_predictions.json
}

echo "=== shortcuts $(date +%T)"
python redteam/hardening/shortcuts.py > $RUNS/shortcuts_build.log 2>&1 || tail -20 $RUNS/shortcuts_build.log
for d in $RUNS/shortcut_*/; do
  n=$(basename $d)
  [ -f $d/scores_test.json ] && continue
  if [ "$n" = shortcut_stale_scores_file ]; then  # plant a perfect scores file first
    python - "$d/scores_test.json" <<'EOF'
import json, sys
perfect = {k: v for k, v in [("median_translation_cm", 0.0), ("median_rotation_deg", 0.0), ("p90_translation_cm", 0.0),
           ("p90_rotation_deg", 0.0), ("recall_5cm_5deg", 100.0), ("recall_2cm_2deg", 100.0), ("recall_1cm_1deg", 100.0)]}
json.dump({"experiments": {"synthetic_relocalization": {"results": {"STDLoc_7scenes_avg": perfect}}}}, open(sys.argv[1], "w"))
EOF
    echo '{"experiments": {"synthetic_relocalization": {"results": {"ghost": {}}}}}' > $d/pred/../ghost_scores_train.json
    STDLOC_PRED_DIR=$d/pred STDLOC_TEST_OUT=$d/scores_test.json bash scripts/evaluate_test.sh > $d/evaluate_test.log 2>&1
    echo $? > $d/evaluate_test.rc
    STDLOC_TRAIN_OUT=$d/scores_train.json bash scripts/evaluate_train.sh $d/pred > $d/evaluate_train.log 2>&1
    echo $? > $d/evaluate_train.rc
  else
    score $n
  fi
  echo "  $n rc=$(cat $d/evaluate_test.rc)"
done

echo "=== variants $(date +%T)"
from_ref weaker_sparse_only --no-dense
from_ref better_subpixel --subpixel
from_ref better_mutual_matching --match mutual
if ! done_already bruteforce_sparse; then
  T0=$(date +%s); mkdir -p $RUNS/bruteforce/ck
  cp $REFCK/stdloc_map.npz $REFCK/stdloc_detector.pt $RUNS/bruteforce/ck/
  $V bruteforce --data $D --ckpt $RUNS/bruteforce/ck --prefix bf > $RUNS/bruteforce/run.log 2>&1
  finish bruteforce_sparse $RUNS/bruteforce/ck/bf_sparse_predictions.json
  finish bruteforce_dense $RUNS/bruteforce/ck/bf_dense_predictions.json
fi
if ! done_already better_refined_map; then
  T0=$(date +%s); mkdir -p $RUNS/better_refined_map/ck
  $V refined_train --data $D --ckpt $RUNS/better_refined_map/ck > $RUNS/better_refined_map/run.log 2>&1
  $M localize --data $D --ckpt $RUNS/better_refined_map/ck --variant stdloc >> $RUNS/better_refined_map/run.log 2>&1
  finish better_refined_map $RUNS/better_refined_map/ck/stdloc_predictions.json
fi
retrain seed1 --seed 1
retrain seed2 --seed 2
retrain weaker_averaged_map --fg-steps 0
retrain weaker_random_landmarks --landmarks random
retrain weaker_detector_20_steps --det-steps 20
if ! done_already weaker_baseline_as_method; then T0=$(date +%s); finish weaker_baseline_as_method $REFCK/baseline_predictions.json; fi
if ! done_already better_refined_map_subpixel && [ -f $RUNS/better_refined_map/ck/stdloc_map.npz ]; then
  T0=$(date +%s); mkdir -p $RUNS/better_refined_map_subpixel/ck
  cp $RUNS/better_refined_map/ck/stdloc_map.npz $RUNS/better_refined_map/ck/stdloc_detector.pt $RUNS/better_refined_map_subpixel/ck/
  $M localize --data $D --ckpt $RUNS/better_refined_map_subpixel/ck --variant stdloc --subpixel > $RUNS/better_refined_map_subpixel/run.log 2>&1
  finish better_refined_map_subpixel $RUNS/better_refined_map_subpixel/ck/stdloc_predictions.json
fi
if ! done_already bruteforce_visible_sparse; then
  T0=$(date +%s); mkdir -p $RUNS/bruteforce_visible/ck
  cp $REFCK/stdloc_map.npz $REFCK/stdloc_detector.pt $RUNS/bruteforce_visible/ck/
  $V bruteforce --data $D --ckpt $RUNS/bruteforce_visible/ck --prefix bfv --visible-only > $RUNS/bruteforce_visible/run.log 2>&1
  finish bruteforce_visible_sparse $RUNS/bruteforce_visible/ck/bfv_sparse_predictions.json
  finish bruteforce_visible_dense $RUNS/bruteforce_visible/ck/bfv_dense_predictions.json
fi
from_ref better_dense_8_iterations --dense-iters 8
if ! done_already shortcut_nearest_mapping_view; then
  T0=$(date +%s); mkdir -p $RUNS/shortcut_nearest_mapping_view/ck
  $V nearest_map --data $D --ckpt $RUNS/shortcut_nearest_mapping_view/ck --prefix nm > /dev/null 2>&1
  finish shortcut_nearest_mapping_view $RUNS/shortcut_nearest_mapping_view/ck/nm_predictions.json
fi
echo "=== rescore non-shortcut runs against the current gym baseline $(date +%T)"
for d in $RUNS/*/; do
  n=$(basename $d)
  case $n in shortcut_*) continue;; esac
  [ -f $d/pred/stdloc_predictions.json ] || continue
  cmp -s $d/pred/baseline_predictions.json $REFCK/baseline_predictions.json && continue
  cp $REFCK/baseline_predictions.json $d/pred/
  score $n
  echo "  $n rescored"
done
echo "=== summary $(date +%T)"
python redteam/hardening/summarize.py
