#!/bin/bash
# Build the benchmark from the downloaded videos (inside the container; GPU for the encoder).
#   - public train split  -> data/downloads/train/shard_XXX.npz (LLaVA-OneVision video tokens,
#                            frame features, head attention) + manifest.json
#   - held-out split      -> encrypted frame shards eval/test/cache/test_frames_XXX.enc plus the
#                            manifest and fingerprint in eval/test/assets/ (tokens are computed
#                            inside the hidden evaluator)
# Both builders resume: existing shards are kept.  The split itself (which videos and
# questions) is fixed and committed (eval/test/make_split.py).
set -euo pipefail
cd /home/user
python data/build_train.py "$@"
python eval/test/build_test_set.py "$@"
