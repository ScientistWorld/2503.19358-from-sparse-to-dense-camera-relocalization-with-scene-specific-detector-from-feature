#!/bin/bash
# Job script.  This iteration's final job: (maintainer step) build the hidden
# benchmark if the public data is not the hardened one, reproduce the reference
# end to end, run the hardening checks, validate.
set -e
cd /home/user
if [ -f eval/test/build_benchmark.py ] && { [ ! -f eval/test/test_labels.json ] || [ ! -f data/synthetic_stdloc/queries_test.npz ] || [ -f data/synthetic_stdloc/manifest.json ]; }; then
  rm -rf data/synthetic_stdloc
  python -m eval.test.build_benchmark
fi
if [ ! -f checkpoints/stdloc_synth/stdloc_train_config.json ] || [ ! -f checkpoints/stdloc_synth/stdloc_predictions.json ] || [ ! -f checkpoints/stdloc_synth/baseline_predictions.json ]; then
  bash scripts/reproduce.sh
fi
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash redteam/hardening/run_checks.sh
python validate.py || echo "validate.py reported errors"
