# Overview

- **Paper ID:** 2503.11187
- **Title:** FastVID: Dynamic Density Pruning for Fast Video Large Language Models
- **Domain:** Video understanding / efficient multimodal inference
- **TL;DR:** FastVID prunes redundant video tokens before LLM prefill using temporal segmentation and density-based token merging, reducing compute while preserving video QA accuracy.

## Short Summary

Video LLMs are expensive because sampled frames produce thousands of visual tokens. FastVID is a training-free pruning method that segments videos by temporal transitions, then retains both salient details and density-peak visual-context anchors inside each segment. On LLaVA-OneVision 7B, the paper reports about 90% token pruning with 98% retained average accuracy and a 7.1x prefill speedup.

## Key Results

- LLaVA-OneVision at 9.7% token retention: 58.1 average accuracy versus 59.3 vanilla.
- Video-token TFLOPs drop from 48.82 to 4.04 in the same setting.
- Ablations show the default segmentation and combined context/detail pruning outperform single-component variants.

## This gym

The frozen LLaVA-OneVision-7B answers held-out VideoMME, MVBench and MLVU questions from the compressed video tokens, at 608 tokens (r = 10%, the paper's setting) and 288 tokens (r = 5%). On the held-out split the reproduced FastVID keeps 98.0% of the unpruned model's average accuracy at 9.7% of the tokens (58.54 vs 59.71), as the paper reports.
