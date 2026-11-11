# Problem Definition

## Research Question

A video-language model turns every sampled frame into hundreds of visual tokens, so a video costs thousands of tokens before the language model reads a single word. How can a training-free, inference-time compression step keep only about 10% of a video's tokens while preserving what the downstream model needs to understand the video: which objects appear, in which frames and shots, and what they look like?

## Setting

Each benchmark video is a sequence of uniformly sampled frames (32 frames, or 64 frames for the long-video experiment) from a multi-shot video: every shot is a static view, a slow pan/zoom or a fast pan/zoom over a real photograph, shots are separated by hard cuts, and a video may cut back to an earlier scene. Every frame has been encoded by a frozen, pretrained SigLIP-B/16-224 vision encoder, giving the same 14 x 14 = 196 tokens-per-frame layout a LLaVA-OneVision video frame has. For every video a method receives:

- `token_features` `[frames, 196, 768]` - penultimate-layer patch tokens of every frame (the tokens a video LLM would consume);
- `salience` `[frames, 196]` - the attention of the encoder's pretrained attention-pooling head over the 196 tokens of the frame;
- `frame_features` `[frames, 768]` - the pooled output of that head, a global descriptor of the frame;
- `retention_ratio` (0.10) and `budget_tokens`, the maximum number of tokens it may keep per video (`frames * floor(196 * 0.10)`: 608 of 6272 tokens for 32 frames, 1216 of 12544 for 64 frames).

The method returns, per video, the positions (`frame * 196 + token`) of the tokens it keeps. Every kept token stays at its original spatio-temporal position; its feature is either the original token or a convex combination (merge) of original tokens of the same video, given as source indices and weights. No labels are given to a method.

## Why It Matters

Prefill cost of a video LLM grows with the number of video tokens (attention quadratically). Removing roughly 90% of the tokens before the language model makes video LLMs much cheaper to run, but only if the retained tokens still carry the objects, their temporal extent and their appearance; pruning that ignores temporal structure or keeps redundant content loses exactly that information.

## Success Criteria

At a fixed token budget, a better compression keeps more of the video's content usable:

- every object stays represented in the frames where it is visible;
- every object is represented at least once in every shot it appears in;
- the retained (possibly merged) features still resemble the objects' appearance;
- the budget is never exceeded; methods are compared at the same budget.
