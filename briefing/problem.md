# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

How can a video-language model process far fewer video tokens at inference time while preserving the temporal events and visual details needed for video understanding?

## Why It Matters

Video inputs create thousands of visual tokens, making the prefill stage of large language models expensive. A good solution lowers compute and memory costs without retraining the model or substantially degrading answer quality.

## Success Criteria

A successful system should keep task-relevant video information under a strict token budget, preserve temporal transitions, retain salient details, maintain broad visual coverage, and reduce a machine-independent compute proxy such as retained token count or FLOPs.
