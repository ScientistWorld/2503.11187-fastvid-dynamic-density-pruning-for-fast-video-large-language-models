# Problem Definition

## Research Question

A video LLM turns every sampled frame into hundreds of visual tokens: LLaVA-OneVision-7B reads 32 frames x 196 tokens = 6272 video tokens per video before it reads the question. How can a training-free compression step, applied to the video tokens before the language model's prefill, keep only about 10% (or 5%) of them while the frozen model still answers questions about the video as well as it does with all of them?

## Setting

Videos and questions come from three public video-QA benchmarks the paper evaluates on: VideoMME (short, medium and long videos, up to an hour), MVBench (19 short-clip tasks: actions, objects, motion, counting, navigation, episodes) and MLVU-dev (long videos, 3 minutes to hours: plot, needle, ego, counting, ordering, anomaly, topic). 32 frames are sampled uniformly from each video and encoded by the frozen LLaVA-OneVision-7B vision tower; for every video a method receives

- `token_features` `[32, 196, 3584]` (float16) - the video tokens exactly as the language model would read them (projected and 2x2-pooled patch features, row-major 14 x 14 per frame);
- `salience` `[32, 196]` - the attention of a frozen, pretrained attention-pooling head (the original SigLIP head) over each frame's tokens;
- `frame_features` `[32, 1152]` - that head's pooled output, a global descriptor of each frame;
- `task.json` - the retention ratio and the token budget per video: `32 * floor(196 * r)`, i.e. 608 tokens at r = 10% and 288 at r = 5%.

The method returns, per video, the positions of the tokens it keeps (`frame * 196 + token`) and for every kept token a convex combination (merge weights) of original tokens of the same video. A kept token is fed to the language model at its own original position (the position ids of the full, unpruned sequence). The method never sees the questions: the same compressed video must serve every question asked about it (query-agnostic compression, reusable across a multi-turn conversation).

## Why It Matters

Prefill cost grows with the number of tokens (attention quadratically). Dropping about 90% of the video tokens before the language model cuts video-token FLOPs by more than 10x, but only if the kept tokens still carry what questions about the video need: which objects and events appear, when, in which order, and how they look. Compression that ignores temporal structure, or keeps redundant near-duplicate content from static stretches, loses exactly that.

## Success Criteria

At a fixed, equal token budget, a better compression lets the frozen model answer more held-out multiple-choice questions correctly (and assign more probability to the correct option), on all three benchmarks, approaching the accuracy of the unpruned model. The budget is a hard constraint and the compression must not depend on the question.
