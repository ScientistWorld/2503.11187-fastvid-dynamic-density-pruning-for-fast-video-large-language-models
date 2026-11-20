#!/bin/bash
# Standard evaluation on the public train split, written to scoring/scores.json
# (same as scripts/evaluate_train.sh with a different output file).  Uses only eval/ and data/.
set -euo pipefail
cd /home/user
mkdir -p scoring
if [ "$#" -gt 0 ]; then
  python eval/train/evaluate.py --scores scoring/scores.json --outputs "$@"
else
  python eval/train/evaluate.py --scores scoring/scores.json
fi
