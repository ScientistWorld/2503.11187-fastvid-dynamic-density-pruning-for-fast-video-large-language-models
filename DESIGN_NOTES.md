# Train/Test Evaluation Design Notes

> **Iteration 12 (final hardening) rebuilt the gym on real video QA**: the frozen LLaVA-OneVision-7B answers held-out VideoMME, MVBench and MLVU questions from the compressed video tokens (see `HARDENING.md`, `briefing/`, `scoring/`). Everything below describes earlier iterations.


## Checks
- Read `eval/train/evaluate.py`, `eval/test/evaluate.py`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `scoring/reference.json`.
- Confirmed `evaluate_test.sh` calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Confirmed both split scripts enumerate `outputs/*.json` when no explicit artifact paths are passed; there is no hardcoded method default.
- Confirmed the split evaluators score method-authored JSON artifacts and do not import from `method/`.
- Grep check found no train/test cross-imports. The only `eval/train` reference in the test evaluator is a comment explaining independence.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n scripts/evaluate_train.sh` and `bash -n scripts/evaluate_test.sh`.

## Changes
- Fixed a reconstruction shortcut in both split evaluators: duplicate `retained_indices` now raise an error. Before this, a method could repeat one retained coordinate many times, keep the retained-token penalty low, and inflate reconstruction with extra submitted features.
- Added `semantic_balance_score` to both split evaluators. It is the minimum of the independent salient-token, context-coverage, boundary-recall, and reconstruction sub-scores, so a method that optimizes only one evidence type is easier to distinguish from a genuinely balanced improvement.
- Added metric descriptions throughout `scoring/reference.json`.
- Set the hardware-dependent `prefill_total_ms` and `prefill_speedup` coefficients to `0.0`; they remain only as archival paper-table context.
- Shifted experiment weights toward the actually scored controlled gym: `controlled_token_pruning` is now `0.99`, while the paper-table reference remains at `0.01` for scale context.

## Runtime Concerns For Next Iteration
- I did not run evaluators or produce score files in this design-only pass. The runner should confirm that existing output artifacts contain no duplicate retained indices under the stricter validation.
- `semantic_balance_score` has no historical values in `scoring/reference.json` results because this pass did not run experiments. The split evaluators will emit it for new train/test scores.
- The controlled benchmark data includes oracle arrays such as `important`, `context_labels`, and `boundaries`; this is already part of the visible problem artifact. The train/test split and balance metric help detect narrow metric tuning, but they cannot fully prevent a future method from reading all oracle arrays directly unless a later data-design pass hides or separates held-out labels.
