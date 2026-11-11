# Research Direction

## Research Problem
Inference-time video-token compression for video-language models: reduce the visual tokens a language model must read to about 10% while keeping the information needed for temporal and visual understanding, without retraining the model.

## Core Contribution
The paper (FastVID) shows that compression which respects the video's temporal structure (grouping redundant consecutive frames, never mixing across scene changes) and keeps both salient details and representative, position-preserving merged context retains far more of a video than spatial-only or content-agnostic pruning at the same budget. Improvements should stay within this family: choosing, merging or re-weighting video tokens before the language model, query-agnostic, under a fixed token budget.

## Approach Scope
A method may change how frames are grouped over time, how many tokens each frame or group receives, how salient or representative tokens are chosen, how tokens are merged and with what weights, and how positions are assigned, as long as it uses only the provided token features, head attention and frame features. Better handling of many short shots (the long-video experiment), of revisited scenes and of camera motion is in scope.

## Out of Bounds
Using the photographs or annotations the benchmark was built from, external labels, detectors or other models; training on the train labels; exceeding or reshaping the token budget; fine-tuning a downstream model; or anything that reads the evaluator's hidden files. Methods that only optimise the label-free `context_reconstruction` diagnostic are not the target either: it carries no weight.
