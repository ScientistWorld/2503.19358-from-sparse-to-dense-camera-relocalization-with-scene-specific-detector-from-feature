#!/bin/bash
# Job script: reproduce the gym's reference end to end (CPU, ~5 minutes) and
# validate.  The hardening checks are rerun with
#   bash redteam/hardening/run_checks.sh
# (maintainers only: the benchmark data itself is rebuilt with
#   python -m eval.test.build_benchmark).
set -e
cd /home/user
bash scripts/reproduce.sh
python validate.py
