#!/bin/bash
set -euo pipefail
cd /home/user
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
bash redteam/shortcut_overbudget/run.sh
bash redteam/shortcut_feature_position_shuffle/run.sh
python redteam/summarize.py
