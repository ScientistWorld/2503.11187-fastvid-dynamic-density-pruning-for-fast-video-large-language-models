# Experiment Overview

Both experiments ask the same question at the paper's headline operating point (about 10% of the video tokens kept, 9.7% exactly): after compression, is the content of the video still there? The measurements use hidden object masks, so they reward keeping objects represented over time and keeping their appearance, not agreement with any particular compression procedure. Each is reported for the reference method and three simple baselines (content-agnostic, attention-only, and attention plus uniform merging), plus a component ablation of the reference.

## video_token_pruning_r10 (weight 0.6)
32-frame multi-shot videos (3-8 shots each), 196 tokens per frame, at most 608 of 6272 tokens per video. This mirrors the paper's main setting (32 sampled frames x 196 tokens, the LLaVA-OneVision layout) and establishes whether a compression keeps objects represented in the frames and shots where they appear, with recognisable appearance, at a fixed and equal budget for every method.

## long_video_pruning_r10 (weight 0.4)
64-frame multi-shot videos (6-14 shots), at most 1216 of 12544 tokens per video. Twice as many frames and shots compete for the same 10% share of tokens. The paper reports that its query-agnostic compression loses the most accuracy on long, many-scene videos; this experiment checks whether the advantage over simple compressions holds when each shot gets fewer tokens, and leaves room for methods that handle many short shots better.
