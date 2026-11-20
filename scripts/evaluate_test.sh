#!/bin/bash
# Held-out evaluation.  With no arguments every method manifest under outputs/*.json is
# run on the held-out videos (frames only the hidden evaluator can decrypt, encoded by the
# frozen LLaVA-OneVision-7B inside the evaluator) and scored by that model's answers to the
# held-out questions; scoring/scores_test.json always gets an entry for every method, with
# worst values for any failure.
set -uo pipefail
cd /home/user
mkdir -p scoring
if [ "$#" -gt 0 ]; then
  python eval/test/evaluate.py --outputs "$@"
else
  python eval/test/evaluate.py
fi
