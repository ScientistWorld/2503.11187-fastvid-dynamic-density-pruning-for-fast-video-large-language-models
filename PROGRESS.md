# Progress

## What Works

- Implemented the actual FastVID token pruning algorithm in `method/fastvid.py`: DySeg frame segmentation, STPrune budget allocation, attention-based token selection, density-peak anchor selection, nearest-anchor assignment, and anchor-centric aggregation.
- Cloned the official code release into `method/FastVID_official/` and used it to cross-check the implementation choices.
- Built a controlled, method-agnostic video-token benchmark in `data/` and baselines in `baseline/`.
- Built `eval/evaluate_pruning.py` so evaluation reads method artifacts from `outputs/` and does not import `method/`.
- `scripts/reproduce.sh` regenerates data if needed, runs baselines, runs FastVID, and writes `scoring/scores.json`.

## Results

Local smoke run:

```text
python validate.py --compare
```

passed after `scripts/reproduce.sh`.

Controlled token-pruning results at 9.375% retained tokens:

| Method | Semantic retention | Salient recall | Context coverage | Boundary recall | Retained ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| uniform | 68.82 | 9.31 | 99.85 | 100.00 | 9.375 |
| attention_only | 60.48 | 100.00 | 14.07 | 100.00 | 9.375 |
| fastvid | 84.29 | 71.48 | 95.86 | 100.00 | 9.375 |

The result supports the paper's core claim on a controlled benchmark: combining dynamic segmentation, density-aware merging, and attention selection preserves more semantic information than single-principle pruning under the same token budget.

## Remaining

- Run inside the compute container through the scheduler and inspect job logs.
- Higher milestones would require integrating the pruning module into a full Video LLM inference stack and running at least one real video QA benchmark such as MVBench, VideoMME, or LongVideoBench.
- Reproducing the paper's headline LLaVA-OneVision and Qwen2.5-VL tables would require downloading the corresponding large model weights and benchmark assets, then running VLLM-style inference.

## Issues

- The full paper benchmarks are large VLLM evaluations. This turn prioritized the minimum reusable core-claim environment rather than full model inference.
- The cloned official repository emits Python syntax warnings during validation because of invalid escape sequences in upstream files; these warnings do not affect the compact reproduction.
- The workspace root `README.md` is currently a special device file in this environment, so the original scaffold README is shown by git as deleted. The active deliverables live in the required briefing, scoring, method, baseline, eval, scripts, data, and environment directories.

## Deviations from Paper

- Paper setup: FastVID is evaluated inside LLaVA-OneVision and Qwen2.5-VL on real video QA benchmarks.
- Reproduction setup: the method is evaluated on a controlled video-token benchmark that exposes salient objects, contextual visual states, and transition boundaries.
- Why: the minimum core-claim target is the pruning algorithm itself, while full VLLM benchmark reproduction requires large model weights and video QA assets. The algorithm was not replaced; only the evaluation scale/resource setting was reduced.
