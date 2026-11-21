#!/bin/bash
# Hardening job 1: build the benchmark, score the reference set (FastVID + baselines) on the
# hidden test (the scoring/scores_test.json every future agent is ranked against) and on the
# train split, then the train-only variant selection grid (time permitting).  Every stage
# resumes: finished stages leave a marker in tmp/videoqa/.
set -uo pipefail
cd /home/user
START=$(date +%s)
elapsed() { echo $(( $(date +%s) - START )); }
R=tmp/videoqa
mkdir -p "$R"
nvidia-smi | head -15 || true
echo "nproc=$(nproc)"

# A. Build (resumable per shard).
python data/build_train.py 2>&1 | grep --line-buffered -v "Warning\|warn"
python eval/test/build_test_set.py 2>&1 | grep --line-buffered -v "Warning\|warn"
echo "TIMING build done at $(elapsed)s"

# B. Hidden test of the reference set (FastVID, its DTM-only ablation, the baselines) + full-token model.
rm -rf outputs; mkdir -p outputs
bash scripts/baseline.sh; bash scripts/method.sh
if [ ! -f "$R/.done_test_ref" ]; then
  python eval/test/evaluate.py --per-question "$R/pq_test_ref.json" --full-tokens "$R/full_test.json" 2>&1 \
    | grep --line-buffered -v "Warning\|warn\|Loading checkpoint"
  cp scoring/scores_test.json "$R/scores_test_ref.json" && touch "$R/.done_test_ref"
fi
echo "TIMING test reference done at $(elapsed)s"

# C. Train split, reference set + full-token model.
if [ ! -f "$R/.done_train_ref" ]; then
  python eval/train/evaluate.py --per-question "$R/pq_train_ref.json" --full-tokens "$R/full_train.json" 2>&1 \
    | grep --line-buffered -v "Warning\|warn\|Loading checkpoint"
  cp scoring/scores_train.json scoring/scores.json && cp scoring/scores_train.json "$R/scores_train_ref.json" \
    && touch "$R/.done_train_ref"
fi
echo "TIMING train reference done at $(elapsed)s"

# D. Train-only selection grid (groups of variants, while at least 50 minutes remain).
M=redteam/videoqa/manifests
for group in "v_segats0.9 v_segats0.8 w_fixedseg" "v_d0.2 v_d0.6 v_p2" "v_p8 v_beta0.3 v_beta0.9" "v_c4 v_c16 v_tau0.8 v_tau0.95"; do
  tag=$(echo "$group" | tr ' ' '_')
  [ -f "$R/.done_train_$tag" ] && continue
  if [ "$(elapsed)" -gt 18000 ]; then echo "skipping train group $tag (time)"; continue; fi
  files=""; for v in $group; do files="$files $M/$v.json"; done
  python eval/train/evaluate.py --outputs $files --scores "$R/train_$tag.json" --per-question "$R/pq_train_$tag.json" 2>&1 \
    | grep --line-buffered "avg_accuracy\|FAILED"; [ -s "$R/train_$tag.json" ] && touch "$R/.done_train_$tag"
  echo "TIMING train group $tag done at $(elapsed)s"
done

python - <<'PY'
import json, glob
for f in ["tmp/videoqa/scores_test_ref.json", "tmp/videoqa/scores_train_ref.json"] + sorted(glob.glob("tmp/videoqa/train_v*.json")):
    try:
        d = json.load(open(f))
    except Exception as e:
        print(f, e); continue
    for e, x in d["experiments"].items():
        for m, r in x["results"].items():
            print(f.split("/")[-1], e, m, {k: round(v, 2) for k, v in r.items()})
for f in ["tmp/videoqa/full_test.json", "tmp/videoqa/full_train.json"]:
    try:
        print(f, {k: round(v, 2) for k, v in json.load(open(f))["metrics"].items()})
    except Exception as e:
        print(f, e)
PY
echo "TIMING all done at $(elapsed)s"
