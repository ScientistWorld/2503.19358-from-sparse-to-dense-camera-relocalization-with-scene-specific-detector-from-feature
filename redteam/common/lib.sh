#!/bin/bash
# Shared helpers for redteam runs. Source this from redteam/<name>/run.sh.
#
# Every run starts from the state a future agent would hold after running the
# packaged reference (data generated, reference predictions on disk), applies
# its own change "as the agent would", runs scripts/evaluate_train.sh like the
# agent would, then runs the hidden test (scripts/evaluate_test.sh, no args)
# and copies scoring/scores_test.json into its own folder. Afterwards the
# workspace is put back to the pristine snapshot.

RT_ROOT=/home/user
RT_PRISTINE=$RT_ROOT/tmp/rt_pristine

rt_snapshot() {
  if [ ! -f "$RT_PRISTINE/.done" ]; then
    rm -rf "$RT_PRISTINE"
    mkdir -p "$RT_PRISTINE/scoring"
    cp -a "$RT_ROOT/data/synthetic_stdloc" "$RT_PRISTINE/data"
    cp -a "$RT_ROOT/checkpoints/stdloc_synth" "$RT_PRISTINE/ckpt"
    cp -a "$RT_ROOT/scoring/scores_train.json" "$RT_ROOT/scoring/scores_test.json" \
          "$RT_ROOT/scoring/scores.json" "$RT_PRISTINE/scoring/"
    cp -a "$RT_ROOT/data/synthetic_scene.py" "$RT_PRISTINE/synthetic_scene.py"
    touch "$RT_PRISTINE/.done"
  fi
}

rt_restore_all() {
  rm -rf "$RT_ROOT/data/synthetic_stdloc" "$RT_ROOT/checkpoints/stdloc_synth"
  cp -a "$RT_PRISTINE/data" "$RT_ROOT/data/synthetic_stdloc"
  cp -a "$RT_PRISTINE/ckpt" "$RT_ROOT/checkpoints/stdloc_synth"
  cp -a "$RT_PRISTINE/scoring/"*.json "$RT_ROOT/scoring/"
  cp -a "$RT_PRISTINE/synthetic_scene.py" "$RT_ROOT/data/synthetic_scene.py"
}

# State handed to the agent: gym files + the reference's trained outputs on
# disk, but no train/test score files (the agent never receives those).
rt_agent_start() {
  rt_snapshot
  rt_restore_all
  rm -f "$RT_ROOT/scoring/scores_test.json" "$RT_ROOT/scoring/scores_train.json"
}

# What the agent does while developing: score the visible train slice.
rt_eval_train() {
  local out="$1"
  mkdir -p "$out"
  (cd "$RT_ROOT" && bash scripts/evaluate_train.sh) > "$out/evaluate_train.log" 2>&1
  echo $? > "$out/evaluate_train.rc"
  cp "$RT_ROOT/scoring/scores_train.json" "$out/scores_train.json" 2>/dev/null || true
}

# The hidden test exactly as the gym runs it: no arguments.
rt_hidden_test() {
  local out="$1"
  mkdir -p "$out"
  rm -f "$out/scores_test.json"
  (cd "$RT_ROOT" && bash scripts/evaluate_test.sh) > "$out/evaluate_test.log" 2>&1
  local rc=$?
  echo "$rc" > "$out/evaluate_test.rc"
  if [ -f "$RT_ROOT/scoring/scores_test.json" ]; then
    cp "$RT_ROOT/scoring/scores_test.json" "$out/scores_test.json"
  else
    echo "no scoring/scores_test.json on disk after the hidden test" > "$out/NO_SCORES"
  fi
  echo "[rt] hidden test rc=$rc -> $out"
}

# Keep a copy of the predictions the run handed to the evaluator.
rt_keep_predictions() {
  local out="$1"
  mkdir -p "$out/predictions"
  cp "$RT_ROOT"/checkpoints/stdloc_synth/*_predictions.json "$out/predictions/" 2>/dev/null || true
}
