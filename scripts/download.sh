#!/bin/bash
# Download every external artifact this environment needs (run on a node with
# internet access, before building data or submitting jobs).  Idempotent: each
# fetch is skipped when its files already exist.
#
# Estimated total download size: ~1.9 GB
#   COCO val2017 images            ~0.8 GB  (http://images.cocodataset.org)
#   COCO 2017 annotations          ~0.25 GB (instances_val2017.json is used)
#   SigLIP-B/16-224 (google/siglip-base-patch16-224, safetensors) ~0.8 GB
# Estimated disk usage after extraction: ~2.6 GB, plus ~1.6 GB of encoded
# video tokens written later by scripts/build_data.sh.

set -euo pipefail

cd /home/user
D=data/downloads
mkdir -p "$D/coco"

# COCO 2017 annotations (only instances_val2017.json is read).
if [ ! -f "$D/coco/annotations/instances_val2017.json" ]; then
  wget -q -O "$D/coco/annotations_trainval2017.zip" \
    http://images.cocodataset.org/annotations/annotations_trainval2017.zip
  unzip -q -o "$D/coco/annotations_trainval2017.zip" -d "$D/coco"
  rm -f "$D/coco/annotations_trainval2017.zip"
fi

# COCO val2017 images (5000 jpgs).
if [ ! -d "$D/coco/val2017" ] || [ "$(ls "$D/coco/val2017" | wc -l)" -lt 5000 ]; then
  wget -q -O "$D/coco/val2017.zip" http://images.cocodataset.org/zips/val2017.zip
  unzip -q -o "$D/coco/val2017.zip" -d "$D/coco"
  rm -f "$D/coco/val2017.zip"
fi

# SigLIP-B/16-224 (vision tower + attention-pooling head are used).
M="$D/siglip-base-patch16-224"
mkdir -p "$M"
for f in config.json preprocessor_config.json model.safetensors; do
  if [ ! -s "$M/$f" ]; then
    curl -sSL --retry 3 -o "$M/$f" "https://huggingface.co/google/siglip-base-patch16-224/resolve/main/$f"
  fi
done

echo "downloads complete: $D"
