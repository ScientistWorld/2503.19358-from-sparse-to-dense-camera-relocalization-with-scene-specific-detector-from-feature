#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: 0 GB (nothing is fetched)
#
# The benchmark has no external assets and no pretrained weights.  Its data
# (data/synthetic_stdloc/: mapping views + SfM-style point cloud, development
# queries with poses, hidden-test query inputs without poses) is tracked in git
# because it is produced by a scene builder whose seeds must stay with the
# hidden evaluator.  This script only checks that the tracked files are in place.
set -e
cd /home/user
mkdir -p data/downloads
for f in mapping.npz queries_dev.npz dev_labels.json queries_test.npz; do
  if [ ! -f "data/synthetic_stdloc/$f" ]; then
    echo "data/synthetic_stdloc/$f is missing: restore it with 'git checkout -- data/synthetic_stdloc'" >&2
    exit 1
  fi
done
echo "benchmark data: $(du -sh data/synthetic_stdloc | cut -f1) in data/synthetic_stdloc (tracked in git)"
