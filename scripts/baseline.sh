#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

DATA=${DATA:-data/fastvid_token_benchmark.npz}
mkdir -p outputs
if [ ! -f "$DATA" ]; then
  python data/token_benchmark.py --output "$DATA"
fi

python baseline/prune_baselines.py --input "$DATA" --output outputs/uniform.json --method uniform --name uniform --retention-ratio 0.10
python baseline/prune_baselines.py --input "$DATA" --output outputs/attention_only.json --method attention_only --name attention_only --retention-ratio 0.10
python baseline/prune_baselines.py --input "$DATA" --output outputs/uniform_r15.json --method uniform --name uniform_r15 --retention-ratio 0.15
python baseline/prune_baselines.py --input "$DATA" --output outputs/attention_only_r15.json --method attention_only --name attention_only_r15 --retention-ratio 0.15
