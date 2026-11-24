#!/bin/bash
# TEMPORARY (redteam iteration): run every redteam check/shortcut, then summarise.
# Restored to the gym's version with git at the end of the iteration.
set -e
cd /home/user
bash redteam/run_all.sh 2>&1 | tee redteam/run_all.log
