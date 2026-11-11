#!/bin/bash
# Register the paper's method (and its DTM-only ablation) as method manifests.
# A manifest outputs/<name>.json names a command with {input} and {output}
# placeholders; the evaluators run it on each experiment's inputs.
# Paper settings: c=8, tau=0.9, d=0.4, p=4, beta=0.6 (kNN k=4); the retention
# ratio is the experiment's operating point read from the input file.
set -euo pipefail
cd /home/user
mkdir -p outputs
cat > outputs/fastvid.json <<'JSON'
{"method": "fastvid", "command": "python method/fastvid.py --input {input} --output {output} --name fastvid", "description": "FastVID, paper settings c=8 tau=0.9 d=0.4 p=4 beta=0.6"}
JSON
cat > outputs/dtm_only.json <<'JSON'
{"method": "dtm_only", "command": "python method/fastvid.py --input {input} --output {output} --name dtm_only --d 1.0", "description": "FastVID ablation: all retained tokens from density-based merging (d=1.0)"}
JSON
echo "registered outputs/fastvid.json outputs/dtm_only.json"
