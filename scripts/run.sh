#!/bin/bash
# Reproduce the reference end to end inside the container (one GPU): build the benchmark if
# needed (decoded frames, LLaVA-OneVision-7B train tokens, encrypted held-out frame shards; about
# 50 minutes), register FastVID and the baselines, score them on the train split
# (scoring/scores_train.json, scoring/scores.json; about 25 minutes) and through the hidden test
# (scoring/scores_test.json; about 90 minutes), then validate the workspace.
# The hardening verification (variants, shortcuts) is described in HARDENING.md and
# redteam/videoqa/README.md.
set -euo pipefail
cd /home/user
nvidia-smi || true
bash scripts/reproduce.sh
python validate.py
