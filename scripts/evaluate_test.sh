#!/bin/bash
# Held-out test-slice evaluation entry point.
#
# With no arguments, this script enumerates outputs/*.json and scores the same
# method names recorded by scoring/scores_train.json. Passing explicit output
# paths is supported, but they must cover every train-scored method.

set -e

cd /home/user

mkdir -p scoring

DATA=${DATA:-data/fastvid_token_benchmark.npz}
if [ ! -f "$DATA" ]; then
  python data/token_benchmark.py --output "$DATA"
fi

if [ "$#" -gt 0 ]; then
  OUTPUTS=("$@")
else
  OUTPUTS=()
  for path in outputs/*.json; do
    if [ -f "$path" ]; then
      OUTPUTS+=("$path")
    fi
  done
fi

if [ "${#OUTPUTS[@]}" -eq 0 ]; then
  echo "No output JSON files found in outputs/." >&2
  exit 1
fi

python eval/test/evaluate.py \
  --data "$DATA" \
  --outputs "${OUTPUTS[@]}" \
  --scores scoring/scores_test.json \
  --methods-from scoring/scores_train.json
