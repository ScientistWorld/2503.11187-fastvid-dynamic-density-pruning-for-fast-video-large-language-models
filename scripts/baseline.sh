#!/bin/bash
# Register the baseline pruning methods as method manifests (see scripts/method.sh).
#   uniform         content-agnostic evenly spaced tokens per frame
#   attention_only  top head-attention tokens per frame
#   visionzip_star  VisionZip after pooling: dominant (attention) + merged contextual tokens, 54:10
set -euo pipefail
cd /home/user
mkdir -p outputs
for m in uniform attention_only visionzip_star; do
  cat > "outputs/$m.json" <<JSON
{"method": "$m", "command": "python baseline/prune_baselines.py --input {input} --output {output} --method $m --name $m"}
JSON
done
echo "registered baseline manifests"
