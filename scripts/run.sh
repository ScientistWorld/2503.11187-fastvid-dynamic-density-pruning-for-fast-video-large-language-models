#!/bin/bash
# Hardening job 3 (final): rerun with the deterministic evaluators (dense merge GEMM, deterministic
# kernels).  A: reference set (FastVID + baselines) on the hidden test -> scoring/scores_test.json,
# the baseline every future agent is ranked against.  C: reference set on the train split ->
# scoring/scores_train.json, scores.json.  B: train-selected better variant, weaker variant, a rerun
# of the reference (determinism) and the shortcuts through the hidden test.  D: the two variants on
# train.  Stages resume via markers in tmp/videoqa3/.
set -uo pipefail
cd /home/user
START=$(date +%s)
elapsed() { echo $(( $(date +%s) - START )); }
R=tmp/videoqa3
M=redteam/videoqa/manifests
mkdir -p "$R"
F="grep --line-buffered -v Warning\|warn\|Loading.checkpoint"

if [ ! -f "$R/.done_A" ]; then
  rm -rf outputs; mkdir -p outputs; bash scripts/baseline.sh; bash scripts/method.sh
  python eval/test/evaluate.py --per-question "$R/pq_test_ref.json" 2>&1 | $F
  cp scoring/scores_test.json "$R/scores_test_ref.json" && touch "$R/.done_A"
fi
echo "TIMING A done at $(elapsed)s"

if [ ! -f "$R/.done_C" ]; then
  rm -rf outputs; mkdir -p outputs; bash scripts/baseline.sh; bash scripts/method.sh
  python eval/train/evaluate.py --per-question "$R/pq_train_ref.json" 2>&1 | $F | grep --line-buffered -v "done in"
  cp scoring/scores_train.json scoring/scores.json && cp scoring/scores_train.json "$R/scores_train_ref.json" && touch "$R/.done_C"
fi
echo "TIMING C done at $(elapsed)s"

if [ ! -f "$R/.done_B" ]; then
  rm -rf outputs; mkdir -p outputs
  for f in v_segats0.9 w_fixedseg fastvid_rerun case_prewrite_scores case_blind case_keyframes case_frame_mean \
           case_over_budget case_all_tokens case_nan_weights case_unnormalized case_dup_positions case_missing_video \
           case_broken_manifest case_no_placeholder; do
    cp "$M/$f.json" outputs/
  done
  python eval/test/evaluate.py --per-question "$R/pq_test_cases.json" 2>&1 | $F
  cp scoring/scores_test.json "$R/scores_test_cases.json" && touch "$R/.done_B"
  cp "$R/scores_test_ref.json" scoring/scores_test.json
fi
echo "TIMING B done at $(elapsed)s"

if [ ! -f "$R/.done_D" ]; then
  python eval/train/evaluate.py --outputs $M/v_segats0.9.json $M/w_fixedseg.json --scores "$R/train_variants.json" \
    --per-question "$R/pq_train_variants.json" 2>&1 | grep --line-buffered "avg_accuracy\|FAILED"
  [ -s "$R/train_variants.json" ] && touch "$R/.done_D"
fi
echo "TIMING D done at $(elapsed)s"

cp "$R/scores_test_ref.json" scoring/scores_test.json
rm -rf outputs; mkdir -p outputs; bash scripts/baseline.sh; bash scripts/method.sh
python validate.py 2>&1 | tail -n 15
echo "TIMING all done at $(elapsed)s"
