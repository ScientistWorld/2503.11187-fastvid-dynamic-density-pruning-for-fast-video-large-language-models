#!/bin/bash
# Train-slice evaluation entry point for future method development.
#
# Mirrors scripts/evaluate.sh: pass output JSON paths as arguments, or omit
# arguments to enumerate every outputs/*.json artifact.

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

python eval/train/evaluate.py --data "$DATA" --outputs "${OUTPUTS[@]}" --scores scoring/scores_train.json
