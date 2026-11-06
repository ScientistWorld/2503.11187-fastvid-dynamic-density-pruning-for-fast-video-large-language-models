# FastVID: Dynamic Density Pruning for Fast Video Large Language Models

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2503.11187"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2503.11187-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2503.11187](https://arxiv.org/abs/2503.11187) |
|:---|:---|
| **Domain** | Video understanding / efficient multimodal inference |
| **TL;DR** | FastVID prunes redundant video tokens before LLM prefill using temporal segmentation and density-based token merging, reducing compute while preserving video QA accuracy. |

## Summary

Video LLMs are expensive because sampled frames produce thousands of visual tokens. FastVID is a training-free pruning method that segments videos by temporal transitions, then retains both salient details and density-peak visual-context anchors inside each segment. On LLaVA-OneVision 7B, the paper reports about 90% token pruning with 98% retained average accuracy and a 7.1x prefill speedup.

## Problem

How can a video-language system process far fewer visual tokens at inference time while preserving the temporal events and visual details needed for video understanding?

## The paper's method

FastVID is a training-free inference-time framework for pruning video tokens before the LLM prefill stage.

## Key results of the paper

- LLaVA-OneVision at 9.7% token retention: 58.1 average accuracy versus 59.3 vanilla.
- Video-token TFLOPs drop from 48.82 to 4.04 in the same setting.
- Ablations show the default segmentation and combined context/detail pruning outperform single-component variants.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.5-xhigh` | +86.4 |
| `gpt-5.6-sol-xhigh` | +41.9 |
| `gpt-5.6-luna-xhigh` | -93.0 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2503.11187 --mode innovate --agent claude-code
sw evaluate 2503.11187
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

