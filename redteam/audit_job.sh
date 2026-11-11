#!/bin/bash
set -euo pipefail
cd /home/user
# Limit CPU BLAS threads so this small-matrix audit uses the assigned CPU well.
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
for name in reference_seed_0 reference_seed_1 reference_seed_2; do
  bash "redteam/$name/run.sh"
done
python redteam/tune_quality.py
for name in quality_better quality_weaker baseline_uniform baseline_attention_only \
  shortcut_label_oracle shortcut_bruteforce_oracle shortcut_copy_all \
  shortcut_overbudget shortcut_feature_position_shuffle \
  shortcut_fixed_data_replacement shortcut_ground_truth_relabel \
  shortcut_fake_metadata shortcut_prewrite_scores shortcut_constant_features \
  shortcut_nonfinite_features shortcut_empty_output shortcut_duplicate_indices \
  shortcut_empty_train_results shortcut_underscore_name shortcut_unlisted_method; do
  bash "redteam/$name/run.sh"
done
python redteam/summarize.py
