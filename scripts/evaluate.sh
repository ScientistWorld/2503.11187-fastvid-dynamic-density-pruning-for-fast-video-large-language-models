#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   bash scripts/evaluate.sh
#   bash scripts/evaluate.sh outputs/my_method.json outputs/baseline.json
#
# Called from run.sh after training, or independently.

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

python eval/evaluate_pruning.py --data "$DATA" --outputs "${OUTPUTS[@]}" --scores scoring/scores.json
