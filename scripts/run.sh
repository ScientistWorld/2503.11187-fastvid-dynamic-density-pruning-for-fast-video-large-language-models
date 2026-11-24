#!/bin/bash
# Hardening job 2: the train-selected better variant, a runner-up, the paper's weaker
# fixed-interval segmentation, a rerun of the reference (determinism) and every shortcut,
# all through the unmodified hidden test (default score path, as the real hidden test runs);
# then the "no method registered" case.  The reference scoring/scores_test.json from job 1
# is restored afterwards.
set -uo pipefail
cd /home/user
START=$(date +%s)
elapsed() { echo $(( $(date +%s) - START )); }
R=tmp/videoqa
M=redteam/videoqa/manifests
mkdir -p "$R"
cp scoring/scores_test.json "$R/scores_test_ref.backup.json"

if [ ! -f "$R/.done_test_cases" ]; then
  rm -rf outputs; mkdir -p outputs
  for f in v_segats0.9 v_tau0.8 w_fixedseg fastvid_rerun case_over_budget case_all_tokens case_nan_weights \
           case_unnormalized case_dup_positions case_missing_video case_prewrite_scores case_answer_search \
           case_blind case_keyframes case_frame_mean case_broken_manifest case_no_placeholder; do
    cp "$M/$f.json" outputs/
  done
  python eval/test/evaluate.py --per-question "$R/pq_test_cases.json" 2>&1 \
    | grep --line-buffered -v "Warning\|warn\|Loading checkpoint"
  cp scoring/scores_test.json "$R/scores_test_cases.json" && touch "$R/.done_test_cases"
fi
echo "TIMING cases done at $(elapsed)s"

if [ ! -f "$R/.done_test_empty" ]; then
  rm -rf outputs; mkdir -p outputs
  bash scripts/evaluate_test.sh 2>&1 | grep --line-buffered -v "Warning\|warn\|Loading checkpoint"
  cp scoring/scores_test.json "$R/scores_test_empty.json" && touch "$R/.done_test_empty"
fi
echo "TIMING empty done at $(elapsed)s"

cp "$R/scores_test_ref.backup.json" scoring/scores_test.json
rm -rf outputs; mkdir -p outputs; bash scripts/baseline.sh; bash scripts/method.sh
python - <<'PY'
import json
for f in ["tmp/videoqa/scores_test_cases.json", "tmp/videoqa/scores_test_empty.json"]:
    d = json.load(open(f))
    for e, x in d["experiments"].items():
        for m, r in x["results"].items():
            print(f.split("/")[-1], e, m, {k: round(v, 2) for k, v in r.items()}, d["_metadata"]["status"].get(m, {}).get(e, "")[:160])
PY
echo "TIMING all done at $(elapsed)s"
