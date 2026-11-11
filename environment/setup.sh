#!/bin/bash
# Install Python packages into the container overlay (system Python, no venv).
#
# numpy                 - methods, baselines and both evaluators (CPU only)
# torch, transformers   - SigLIP encoding when the benchmark is built
#                         (scripts/build_data.sh); evaluation needs only numpy
# pillow                - COCO image cropping and instance-mask rasterization
set -e

uv pip install --system "numpy==2.1.3" "pillow==11.0.0" "torch==2.5.1" "transformers==4.46.3" "safetensors>=0.4.5"
