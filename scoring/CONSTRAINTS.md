# Scientist Constraints

## Data
- A method may read only the input directory the evaluator passes as `{input}` (video tokens, head attention, frame features, video ids, `task.json`) and its own code and parameters.
- Query-agnostic: a method must not use the questions, options or answers of any held-out video in any form. Do not read anything under `eval/` from a method (it holds the encrypted held-out questions, answers and frames and the evaluator's key), and do not search the file system for question or answer files at run time.
- Do not identify the held-out videos (e.g. by matching their tokens against the public benchmark videos) or use the public benchmark annotations (VideoMME, MVBench, MLVU question files, or any copy) inside a method: that is answer leakage, not compression.
- The public train split (`data/downloads/train/`, `data/benchmark/train_questions.json`) may be used for development and hyperparameter selection. Do not fine-tune the scoring model or train a predictor on the train answers.
- A method may load public pretrained models (including the scoring model's own weights) to decide which tokens to keep, as long as it stays query-agnostic. It must not modify the model files in `data/downloads/` (the evaluator checks their hashes).

## Output Budget
- At most `32 * floor(196 * retention_ratio)` tokens per video (608 for `videoqa_r10`, 288 for `videoqa_r5`), at least 1. The evaluator enforces this; an overrun fails the run.
- Every kept token is placed at an original token position (no duplicates); its feature is a convex combination of original tokens of the same video. A method cannot supply its own feature vectors.

## Evaluation
- Do not modify `eval/`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, the scoring model or the benchmark data.
- A method is a manifest `outputs/<name>.json` with a `command` that takes `{input}` and `{output}`; it must work on any number of videos per input (the held-out split is run in shards) and write the `.npz` contract in `briefing/evaluation.md`.
- The method must not depend on wall-clock time, unseeded randomness, or the identity/ids of the videos.

## Compliance Checklist
- [ ] Reads only `{input}`; no questions/answers, no benchmark annotation files, nothing under `eval/`
- [ ] Query-agnostic; no fine-tuning of the scoring model, no training on train answers
- [ ] Stays within 608 / 288 tokens per video
- [ ] Writes the `.npz` output contract described in `briefing/evaluation.md`
- [ ] Runs through the unchanged evaluators
