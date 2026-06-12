# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

FastVID is a training-free inference-time framework for pruning video tokens before the LLM prefill stage.

## Approach

The method first computes cosine similarity between adjacent frame-level features and creates temporally ordered segments from low-similarity transitions and a minimum segment count. Within each segment it keeps a fixed ratio of tokens split between attention-based token selection and density-based token merging. The density branch selects anchor tokens from periodic anchor frames using density-peak scores, assigns segment tokens to the closest anchors by cosine similarity, and updates anchors with anchor-centric aggregation while preserving their original positions.

## Main Claims

The primary claim is that video-token pruning can remove roughly 90% of video tokens while maintaining most video QA accuracy. Secondary claims are that dynamic temporal segmentation improves over fixed or cluster-based segmentation, combining attention-selected details with density-merged context is better than either alone, and input-stage compression reduces prefill compute and latency.
