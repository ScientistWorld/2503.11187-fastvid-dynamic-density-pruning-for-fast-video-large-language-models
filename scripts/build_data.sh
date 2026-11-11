#!/bin/bash
# Build the video-token benchmark from the downloaded COCO images and SigLIP
# encoder (GPU recommended; ~5k frames are encoded).  Run inside the container.
#   - public train split  -> data/downloads/<experiment>_train_{inputs,labels}.npz
#   - held-out test split -> encrypted inputs in data/downloads/ plus labels and
#     fingerprints owned by the hidden evaluator in eval/test/assets/
# Both steps skip work that already exists.
set -euo pipefail
cd /home/user
python data/build_train.py
python eval/test/build_test_set.py
