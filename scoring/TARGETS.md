# Evaluation Targets

All targets are measured on the held-out split by `bash scripts/evaluate_test.sh` (no arguments; every manifest under `outputs/` is run and scored). Reference values are in `scoring/reference.json` (`results.fastvid`, type `proposed`); the paper's own video-QA numbers are under `_paper_reported` and are not on this gym's scale.

## Primary: video_token_pruning_r10
Keep objects represented and recognisable in 32-frame multi-shot videos at 9.7% of the tokens.
- **Metric**: `video_understanding_score` (higher is better), with its components `frame_object_recall`, `shot_object_recall`, `object_feature_fidelity` (higher is better).
- **Run**: register a manifest in `outputs/`, then `bash scripts/evaluate_train.sh` (development) / `bash scripts/evaluate_test.sh` (held-out).

## Secondary: long_video_pruning_r10
Same measurement on 64-frame videos with 6-14 shots at 9.7% of the tokens (the setting where the paper reports its largest accuracy loss).
- **Metric**: `video_understanding_score` and the same components (higher is better).

## Constraint: token budget (both experiments)
The comparison is only meaningful at an equal budget.
- **Metric**: at most 608 (32 frames) / 1216 (64 frames) tokens per video, enforced by the evaluator; any overrun, invalid position or invalid merge weight fails the run and scores the worst value of every metric. `retained_token_ratio` and `avg_retained_tokens` are reported (lower uses fewer tokens; not ranked).

## Comparisons (both experiments)
The reference must beat simple compressions at the same budget.
- **Metric**: `video_understanding_score` of `uniform`, `attention_only`, `visionzip_star` (registered by `scripts/baseline.sh`) versus the reference; the paper's direction is reference > VisionZip* (Table 1, Table 2).

## Ablation (both experiments)
Selecting salient tokens and merging context tokens are complementary: dropping the salient-token part (`dtm_only`, all tokens from density-based merging) scores below the full reference, as in the paper's Table 6.
- **Metric**: `video_understanding_score` of `dtm_only` versus `fastvid`.

## Diagnostic only
`context_reconstruction` is reported but carries no weight: it needs no labels, so it can be optimised directly by search.
