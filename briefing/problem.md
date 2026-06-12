# Problem Definition

## Research Question

How can a video-language system process far fewer visual tokens at inference time while preserving the temporal events and visual details needed for video understanding?

## Setting

Each benchmark example is represented as a sequence of frame-level token features with labels for sparse salient details, broad visual context, and temporal transition boundaries. A submitted method must output a compact set of retained or merged token records for the same examples under a fixed token budget.

## Why It Matters

Video inputs create thousands of visual tokens, making the prefill stage of large language models expensive. A good solution lowers compute and memory cost without retraining the downstream model or substantially degrading the information available for answer generation.

## Success Criteria

A successful system should:
- preserve sparse task-relevant details;
- preserve broad visual context across the video;
- retain evidence on both sides of temporal transitions;
- keep retained-token count and compute proxies within the required budget.
