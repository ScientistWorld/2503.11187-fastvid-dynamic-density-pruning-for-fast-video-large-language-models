#!/bin/bash
# Reproduce the reference end to end inside the container: build the benchmark
# (public train split and the encrypted held-out split, skipped when present),
# register FastVID and the baselines, and score them on train
# (scoring/scores_train.json, scoring/scores.json) and on the held-out split
# (scoring/scores_test.json).  The hardening audit harness is separate:
# python redteam/hardening/run_cases.py
set -euo pipefail
cd /home/user
nvidia-smi || true
python -c "import numpy, torch, transformers, PIL; print('numpy', numpy.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"
bash scripts/reproduce.sh
python validate.py --post-design || true
