#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

DATA=${DATA:-data/fastvid_token_benchmark.npz}
mkdir -p outputs
if [ ! -f "$DATA" ]; then
  python data/token_benchmark.py --output "$DATA"
fi

python method/fastvid.py --input "$DATA" --output outputs/fastvid.json \
  --retention-ratio 0.10 --c 8 --tau 0.90 --d 0.40 --p 4 --beta 0.60 --knn-k 4

bash scripts/evaluate.sh
