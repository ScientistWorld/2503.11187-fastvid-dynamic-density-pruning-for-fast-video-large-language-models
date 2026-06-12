# Research Direction

## Research Problem
This benchmark studies inference-time video-token compression for video-language models. The goal is to reduce the number of video tokens processed by the language model while preserving information needed for temporal and visual understanding.

## Core Contribution
The paper's contribution is a training-free, input-stage video-token pruning strategy that preserves both temporal structure and visual context. Improvements should stay within this family: selecting, merging, or reweighting video tokens before LLM prefill under a fixed token budget.

## Approach Scope
Work should focus on token-level compression policies for sampled video frames. A method may change how temporal groups are formed, how salient or representative tokens are chosen, how tokens are merged, or how positional structure is preserved.

## Out of Bounds
Replacing the problem with downstream model fine-tuning, using a larger Video LLM, adding external data, or bypassing token pruning by generating answers directly is outside scope. The benchmark is about efficient video-token representations, not general model scaling.
