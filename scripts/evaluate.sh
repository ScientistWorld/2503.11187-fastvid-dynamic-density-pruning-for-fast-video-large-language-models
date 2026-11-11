#!/bin/bash
# Standard evaluation on the public development split.
# Runs every method manifest under outputs/*.json (or the manifests given as
# arguments) on the train inputs, recomputes all metrics from the raw outputs
# and writes scoring/scores.json.  Uses only eval/ and data/.
set -euo pipefail
cd /home/user
mkdir -p scoring
if [ "$#" -gt 0 ]; then
  python eval/train/evaluate.py --scores scoring/scores.json --outputs "$@"
else
  python eval/train/evaluate.py --scores scoring/scores.json
fi
