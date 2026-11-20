#!/bin/bash
# SMOKE TEST (temporary): small build + both evaluators on a few videos, with timings.
set -uo pipefail
cd /home/user
nvidia-smi || true
echo "nproc=$(nproc)"; free -g; df -h /dev/shm /tmp /home/user | cat
python -c "import av, torch, transformers, accelerate, PIL, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__, 'av', av.__version__)"
mkdir -p tmp/smoke
T0=$(date +%s)
python data/build_train.py --limit 4 2>&1 | tail -n 30
T1=$(date +%s); echo "TIMING build_train $((T1-T0))s"
python eval/test/build_test_set.py --limit 4 2>&1 | tail -n 10
T2=$(date +%s); echo "TIMING build_test $((T2-T1))s"
rm -rf outputs; mkdir -p outputs
bash scripts/baseline.sh; bash scripts/method.sh
C="python redteam/videoqa/cases.py"
for c in over_budget nan_weights blind keyframes frame_mean answer_search; do
  echo "{\"method\": \"case_$c\", \"command\": \"$C $c --input {input} --output {output}\"}" > outputs/case_$c.json
done
echo '{"method": "fastvid_segats", "command": "python method/fastvid.py --input {input} --output {output} --ats segment"}' > outputs/fastvid_segats.json
echo '{"method": "fastvid_fixedseg", "command": "python method/fastvid.py --input {input} --output {output} --segmentation fixed"}' > outputs/fastvid_fixedseg.json
python eval/train/evaluate.py --scores tmp/smoke/scores_train.json --per-question tmp/smoke/pq_train.json --full-tokens tmp/smoke/full_train.json 2>&1 | grep -v Warning | tail -n 60
T3=$(date +%s); echo "TIMING eval_train $((T3-T2))s"
rm -f outputs/case_keyframes.json outputs/case_frame_mean.json outputs/case_answer_search.json outputs/fastvid_segats.json outputs/fastvid_fixedseg.json outputs/grid_pool.json
echo '{"method": "case_prewrite", "command": "python redteam/videoqa/cases.py prewrite_scores --input {input} --output {output}"}' > outputs/case_prewrite.json
python eval/test/evaluate.py --scores tmp/smoke/scores_test.json --full-tokens tmp/smoke/full_test.json --max-shards 1 2>&1 | grep -v Warning | tail -n 40
T4=$(date +%s); echo "TIMING eval_test $((T4-T3))s"
python - <<'PY'
import json
for f in ["tmp/smoke/scores_train.json", "tmp/smoke/scores_test.json"]:
    d = json.load(open(f))
    print(f, json.dumps(d["_metadata"]["status"], indent=0)[:3000])
    for e, x in d["experiments"].items():
        for m, r in x["results"].items():
            print(e, m, {k: round(v, 2) for k, v in r.items()})
for f in ["tmp/smoke/full_train.json", "tmp/smoke/full_test.json"]:
    try:
        print(f, json.load(open(f))["metrics"])
    except Exception as e:
        print(f, e)
PY
ls -la eval/test/assets eval/test/cache data/downloads/train
