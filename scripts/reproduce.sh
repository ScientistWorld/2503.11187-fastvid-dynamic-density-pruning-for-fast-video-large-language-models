#!/bin/bash
# Reproduce the reference results end to end (inside the container):
# build the benchmark if needed, register FastVID and the baselines, then score
# them on the train split (scores_train.json, scores.json) and the held-out
# split (scores_test.json).
set -euo pipefail
cd /home/user
bash scripts/build_data.sh
rm -rf outputs
mkdir -p outputs
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
