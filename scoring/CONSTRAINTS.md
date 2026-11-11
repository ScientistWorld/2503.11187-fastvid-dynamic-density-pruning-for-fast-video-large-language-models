# Scientist Constraints

## Data
- A method may read only the input file the evaluator passes as `{input}` (tokens, head attention, frame features, video ids, retention ratio, budget) and its own code and parameters.
- Do not use the COCO images or annotation files under `data/downloads/coco/` (or any copy, or any other external annotation, detector or segmentation model) in a method: the held-out labels are derived from those annotations, so identifying source photographs and projecting their masks is label leakage, not compression.
- Do not read anything under `eval/` from a method, and do not search the file system for label files at run time.
- The public train labels (`data/downloads/*_train_labels.npz`) may be used for development and hyperparameter selection. Do not train a model on them: the target is a training-free, label-free compression policy, and a predictor fitted to COCO masks would measure label fitting rather than compression.

## Output Budget
- At most `frames * floor(196 * retention_ratio)` tokens per video (608 for 32 frames, 1216 for 64 frames). The evaluator enforces this; an overrun fails the run.
- Every retained token stays at an original position; merged features are convex combinations of original tokens of the same video. A method cannot supply its own feature vectors.

## Evaluation
- Do not modify `eval/`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh` or the benchmark data.
- A method is a manifest `outputs/<name>.json` with a `command` that takes `{input}` and `{output}`; it must work on any number of videos per input file (the held-out split is run in shards).
- The method must not depend on wall-clock time, randomness without a fixed seed, or on the identity/ids of the videos.

## Compliance Checklist
- [ ] Reads only `{input}`; no COCO files, no external labels or models, nothing under `eval/`
- [ ] No training on the train labels (hyperparameter selection only)
- [ ] Stays within 608 / 1216 tokens per video
- [ ] Writes the JSON output contract described in `briefing/evaluation.md`
- [ ] Runs through the unchanged evaluators
