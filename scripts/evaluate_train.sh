#!/bin/bash
# Train-split evaluation for method development (GPU: the frozen LLaVA-OneVision-7B answers
# the train questions).  With no arguments every method manifest under outputs/*.json is run
# on the public train inputs and scored; raw outputs go to outputs/runs/train/.
set -euo pipefail
cd /home/user
mkdir -p scoring
if [ "$#" -gt 0 ]; then
  python eval/train/evaluate.py --outputs "$@"
else
  python eval/train/evaluate.py
fi
