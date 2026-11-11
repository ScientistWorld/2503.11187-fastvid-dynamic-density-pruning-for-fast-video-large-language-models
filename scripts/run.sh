#!/bin/bash
# Final hardening job: rebuild the benchmark (608/1216-token budget field,
# 96 + 96 held-out videos in 24-video encrypted shards, encrypted hidden labels),
# reproduce the reference end to end, then re-run the variants and every
# shortcut through the hidden test (redteam/hardening/run_cases.py).
set -euo pipefail
cd /home/user
nvidia-smi || true
python -c "import numpy, torch, transformers, PIL; print('numpy', numpy.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"
python data/build_train.py --force
python eval/test/build_test_set.py --force
bash scripts/reproduce.sh
python redteam/hardening/data_stats.py || true
python redteam/hardening/run_cases.py
python validate.py --post-design || true
