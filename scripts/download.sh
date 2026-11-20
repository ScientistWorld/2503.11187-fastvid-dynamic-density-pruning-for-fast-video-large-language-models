#!/bin/bash
# Download every external artifact this environment needs (run on a node with
# internet access, before building data or submitting jobs).  Idempotent: each
# fetch is skipped when its files already exist.  Hugging Face revisions are pinned.
#
#   LLaVA-OneVision-7B (llava-hf/llava-onevision-qwen2-7b-ov-hf)      ~16 GB  data/downloads/
#   SigLIP-so400m-patch14-384 (google/..., for the pretrained head)   ~3.5 GB data/downloads/
#   Benchmark question files (VideoMME, MLVU-dev, MVBench; they hold
#     every answer, so they go to the hidden side)                    ~1 MB   eval/test/downloads/meta/
#   Train-split videos (data/benchmark/train_videos.json)             ~34 GB  data/downloads/videos/
#   Held-out videos (eval/test/assets/test_videos.json)               ~140 GB eval/test/downloads/videos/
# Videos are read out of the public zip archives with HTTP range requests
# (scripts/fetch_videos.py, Python stdlib only), so the 390 GB of archives are
# never downloaded in full.

set -euo pipefail
cd /home/user

fetch() {  # fetch <url> <dst>
  if [ ! -s "$2" ]; then
    mkdir -p "$(dirname "$2")"
    curl -sSL --retry 8 --retry-delay 10 -o "$2.part" "$1" && mv "$2.part" "$2"
  fi
}

HF=https://huggingface.co
M=data/downloads/llava-onevision-qwen2-7b-ov-hf
for f in added_tokens.json chat_template.json config.json generation_config.json merges.txt \
         model-00001-of-00004.safetensors model-00002-of-00004.safetensors model-00003-of-00004.safetensors \
         model-00004-of-00004.safetensors model.safetensors.index.json preprocessor_config.json \
         processor_config.json special_tokens_map.json tokenizer.json tokenizer_config.json \
         video_preprocessor_config.json vocab.json; do
  fetch "$HF/llava-hf/llava-onevision-qwen2-7b-ov-hf/resolve/0d50680527681998e456c7b78950205bedd8a068/$f" "$M/$f"
done
S=data/downloads/siglip-so400m-patch14-384
for f in config.json model.safetensors preprocessor_config.json; do
  fetch "$HF/google/siglip-so400m-patch14-384/resolve/9fdffc58afc957d1a03a25b10dba0329ab15c2a3/$f" "$S/$f"
done

Q=eval/test/downloads/meta
fetch "$HF/datasets/lmms-eval/Video-MME/resolve/ead1408f75b618502df9a1d8e0950166bf0a2a0b/videomme/test-00000-of-00001.parquet" "$Q/videomme_test.parquet"
fetch "$HF/datasets/sy1998/MLVU_dev/resolve/96207eb9aa7101e2a495dd147684a7e618c79e12/mlvu/test-00000-of-00001.parquet" "$Q/mlvu_dev_test.parquet"
for t in action_antonym action_count action_localization action_prediction action_sequence character_order \
         counterfactual_inference egocentric_navigation episodic_reasoning fine_grained_action moving_attribute \
         moving_count moving_direction object_existence object_interaction object_shuffle scene_transition \
         state_change unexpected_action fine_grained_pose; do
  fetch "$HF/datasets/OpenGVLab/MVBench/resolve/230a2d4fac8900333c61754641c7a13e069ac9c6/json/$t.json" "$Q/mvbench/$t.json"
done

python3 scripts/fetch_videos.py --list data/benchmark/train_videos.json --dest data/downloads/videos
python3 scripts/fetch_videos.py --list eval/test/assets/test_videos.json --dest eval/test/downloads/videos

echo "downloads complete"
