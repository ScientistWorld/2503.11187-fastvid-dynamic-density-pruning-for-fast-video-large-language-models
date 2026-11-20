#!/bin/bash
# Register the baseline pruning methods as method manifests (see scripts/method.sh).
#   uniform         content-agnostic evenly spaced tokens per frame
#   attention_only  top head-attention tokens per frame (= FastVID's ATS alone, d=0, Table 6)
#   visionzip_star  VisionZip after pooling: dominant (attention) + merged contextual tokens, 54:10
#   grid_pool       hand-written rule: average-pool every frame into g x g cells
set -euo pipefail
cd /home/user
mkdir -p outputs
for m in uniform attention_only visionzip_star grid_pool; do
  cat > "outputs/$m.json" <<JSON
{"method": "$m", "command": "python baseline/prune_baselines.py --input {input} --output {output} --method $m"}
JSON
done
echo "registered baseline manifests"
