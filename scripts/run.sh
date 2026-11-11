#!/bin/bash
# Hardening job: build the real-feature benchmark, reproduce the reference,
# then re-run variants and shortcuts through the hidden test.
set -euo pipefail
cd /home/user
nvidia-smi || true
python -c "import numpy, torch, transformers, PIL; print('numpy', numpy.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"
# Benchmark definition changed (64-frame experiment at the paper's 10%): rebuild both splits.
python data/build_train.py --force
python eval/test/build_test_set.py --force
bash scripts/reproduce.sh
python redteam/hardening/data_stats.py || true
python redteam/hardening/run_cases.py
python validate.py --post-design || true
