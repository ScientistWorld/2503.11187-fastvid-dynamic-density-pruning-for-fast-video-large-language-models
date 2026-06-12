# Experiment Overview

## llava_onevision_r10_paper_reported
Records the paper's original LLaVA-OneVision-7B target for roughly 10% retained video tokens. It establishes the intended benefit and constraint at the full Video LLM scale: preserve average video QA accuracy while reducing token count, FLOPs, and prefill time.

## controlled_token_pruning
Tests whether a compressed set of video-token artifacts preserves sparse important details, broad visual context, and temporal boundary evidence while staying within the same retained-token budget as the comparison methods. The experiment includes the minimum 10% retention setting and an additional 15% retention setting to check that the result holds across a small compression sweep. This is the reproduced scaled benchmark, not a paper-reported table.
