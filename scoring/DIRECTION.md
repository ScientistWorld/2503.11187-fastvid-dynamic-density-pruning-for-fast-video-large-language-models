# Research Direction

## Research Problem
Inference-time video-token compression for video LLMs: reduce the visual tokens the language model reads to about 10% (and 5%) while keeping its video question-answering accuracy, without retraining the model and without knowing the question.

## Core Contribution
The paper (FastVID) shows that compression which respects the video's temporal structure (grouping redundant consecutive frames, never mixing across scene changes) and keeps both salient details and representative, position-preserving merged context retains far more of a video LLM's accuracy than spatial-only or content-agnostic pruning at the same budget (98% of the unpruned accuracy at 9.7% of the tokens on LLaVA-OneVision-7B). Improvements should stay within this family: choosing, merging or re-weighting video tokens before the language model, query-agnostic, under a fixed token budget.

## Approach Scope
A method may change how frames are grouped over time, how many tokens each frame or segment receives, how salient or representative tokens are chosen (including with query-agnostic signals from the frozen model itself), how tokens are merged and with what weights, and which original positions kept tokens occupy. Spending a scarce budget better on long, redundant or fast-changing videos (the 5% experiment) is in scope.

## Out of Bounds
Using the questions or answers of held-out videos (query-aware selection is a different problem), the benchmark annotation files, or anything under `eval/`; exceeding the token budget; supplying feature vectors that are not convex combinations of the original tokens; fine-tuning or replacing the scoring model.
