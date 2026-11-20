#!/bin/bash
# Register the paper's method (and its DTM-only ablation, Table 6) as method manifests.
# A manifest outputs/<name>.json names a command with {input} and {output} placeholders;
# the evaluators run it on each experiment's input directory (see data/pruning_io.py).
# Paper settings: c=8, tau=0.9, d=0.4, p=4, beta=0.6 (kNN k=4); the retention ratio is
# the experiment's operating point, read from {input}/task.json.
set -euo pipefail
cd /home/user
mkdir -p outputs
cat > outputs/fastvid.json <<'JSON'
{"method": "fastvid", "command": "python method/fastvid.py --input {input} --output {output}", "description": "FastVID, paper settings c=8 tau=0.9 d=0.4 p=4 beta=0.6"}
JSON
cat > outputs/dtm_only.json <<'JSON'
{"method": "dtm_only", "command": "python method/fastvid.py --input {input} --output {output} --d 1.0", "description": "FastVID ablation: every retained token from density-based merging (d=1.0)"}
JSON
echo "registered outputs/fastvid.json outputs/dtm_only.json"
