#!/bin/bash
# TEMPORARY (calibration sweep for the hardening iteration); restored to the
# end-to-end reproduction before the iteration ends.
set -e
cd /home/user
bash tmp/calib/run_calib3.sh 2>&1 | tee -a tmp/calib/run3.log
