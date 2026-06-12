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

python method/fastvid.py --input "$DATA" --output outputs/fastvid.json --name fastvid \
  --retention-ratio 0.10 --c 8 --tau 0.90 --d 0.40 --p 4 --beta 0.60 --knn-k 4
python method/fastvid.py --input "$DATA" --output outputs/fastvid_r15.json --name fastvid_r15 \
  --retention-ratio 0.15 --c 8 --tau 0.90 --d 0.40 --p 4 --beta 0.60 --knn-k 4
python method/fastvid.py --input "$DATA" --output outputs/dtm_only.json --name dtm_only \
  --retention-ratio 0.10 --c 8 --tau 0.90 --d 1.00 --p 4 --beta 0.60 --knn-k 4

bash scripts/evaluate.sh
