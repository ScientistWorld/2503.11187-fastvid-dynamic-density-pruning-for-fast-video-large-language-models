# Evaluation

## What is measured

The frozen LLaVA-OneVision-7B (`llava-hf/llava-onevision-qwen2-7b-ov-hf`, float16) answers multiple-choice questions about each video from the compressed video tokens. The evaluator rebuilds every kept token itself from the original tokens and the method's merge weights, places it at its original position id, appends the model's video-end token and the question (the lmms-eval prompt of each benchmark, the model's chat template), and reads the answer as the option letter with the highest logit after the benchmark's answer prefix (`Best option: (` for MVBench and MLVU, none for VideoMME). Greedy and deterministic.

Per experiment (higher is better):

- `avg_accuracy` - mean of the three benchmark accuracies, in percent (primary; the paper's "Avg. Acc.").
- `videomme_accuracy`, `mvbench_accuracy`, `mlvu_accuracy` - percentage of that benchmark's held-out questions answered correctly.
- `correct_option_probability` - the model's softmax probability on the correct option (over the option letters), averaged per benchmark then over benchmarks, in percent. Same quantity as accuracy, with about half the sampling noise.

Reported, not ranked: `retained_token_ratio` (percent of the 6272 tokens kept) and `avg_retained_tokens`.

For orientation, the unpruned model (all 6272 tokens, not a valid submission) scores `avg_accuracy` 59.71 on the held-out split (VideoMME 58.64, MVBench 56.59, MLVU 63.90).

## Constraint

The token budget is fixed by the evaluator: at most `32 * floor(196 * r)` tokens per video, 608 (9.7%) for `videoqa_r10` and 288 (4.6%) for `videoqa_r5`, at least 1. A video over budget, a missing video, duplicate or out-of-range positions, a kept token without sources, or merge weights that are not finite, non-negative and summing to 1 fail the run; a failed run receives the worst value of every metric of that experiment (accuracy and probability 0, ratio 100%).

## Protocol

A method is registered as a manifest `outputs/<name>.json`:

```json
{"method": "my_method", "command": "python my_code.py --input {input} --output {output}"}
```

`{input}` is a directory holding `features.npz` (`token_features`, `frame_features`, `salience`, `video_ids`) and `task.json` (`experiment`, `retention_ratio`, `budget_per_video`, `frames`, `tokens_per_frame`, `grid`). `{output}` is the path of an `.npz` the command must write:

| array | shape | meaning |
|---|---|---|
| `video_ids` | (V,) | the input video ids |
| `keep_ptr` | (V+1,) | `positions[keep_ptr[i]:keep_ptr[i+1]]` are video i's kept tokens |
| `positions` | (K,) | flat index `frame * 196 + token` where each kept token is placed |
| `src_ptr` | (K+1,) | `src_index/src_weight[src_ptr[j]:src_ptr[j+1]]` build kept token j |
| `src_index` | (S,) | flat indices of the original tokens merged into a kept token |
| `src_weight` | (S,) | convex weights (non-negative, summing to 1 per kept token) |

A plain pruned token is a single source (itself) with weight 1. `data/pruning_io.py` (`load_inputs`, `OutputWriter`) reads the input and writes this format. The command is run once per experiment and per shard of videos, so it must handle any number of videos per input; it may use the GPU.

- `bash scripts/evaluate_train.sh` (and `scripts/evaluate.sh`) runs every manifest on the public train split (`data/downloads/train/shard_XXX.npz`, 606 videos, 916 questions with answers in `data/benchmark/train_questions.json`) and writes `scoring/scores_train.json` (`scoring/scores.json`). Raw outputs stay under `outputs/runs/train/`. Needs a GPU for the scoring model; about 5 minutes per method.
- `bash scripts/evaluate_test.sh` runs every manifest on the held-out split (2377 videos, 3622 questions: VideoMME 1296, MVBench 1495, MLVU 831), which only the hidden evaluator can decode, and writes `scoring/scores_test.json`. About 20 minutes per method.

Train and held-out videos are disjoint and drawn the same way from the same benchmarks (stratified by VideoMME duration, MVBench task and MLVU task).

## Baselines

All at the same budget (`k = floor(196 r)` tokens per frame, 19 at r = 10%, 9 at r = 5%):

- `uniform` - k evenly spaced tokens of every frame.
- `attention_only` - the k tokens of every frame with the highest head attention.
- `visionzip_star` - VisionZip applied after pooling, per frame: dominant tokens by head attention and contextual merged tokens in a 54:10 ratio (the paper's VisionZip*).
- `grid_pool` - every frame average-pooled into g x g cells, g = floor(sqrt(k)) (a hand-written rule).
- `dtm_only` - the reference method's ablation with all tokens from its merging component.

`scoring/reference.json` holds the reference method's held-out results (the target to beat) and the baselines'; the paper's own numbers are kept under `_paper_reported`.
