#!/bin/bash
# Install Python packages into the container overlay (system Python, no venv).
#
# torch, transformers, accelerate, safetensors - LLaVA-OneVision-7B (video encoder for the
#                                                method inputs, and the frozen QA scorer)
# av, pillow                                   - video decoding and frame resizing (data build)
# numpy                                        - methods, baselines, evaluators
# pyarrow                                      - only to rerun eval/test/make_split.py (parquet question files)
set -e

uv pip install --system "numpy==2.1.3" "pillow==11.0.0" "torch==2.5.1" "transformers==4.46.3" \
    "accelerate==1.1.1" "safetensors>=0.4.5" "av==13.1.0" "pyarrow==18.1.0"
