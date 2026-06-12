# Evaluation Targets

## Primary: controlled_token_pruning
Tests whether a compressed video-token representation preserves the semantic evidence needed for downstream video understanding under strict token budgets.
- **Metric**: `semantic_retention_score` (higher is better)
- **Run**: produce one or more `outputs/*.json` artifacts, then run `bash scripts/evaluate.sh`

## Constraint: controlled_token_pruning
Tests whether semantic retention is achieved without increasing the retained-token budget at the 10% and 15% controlled retention settings.
- **Metric**: `retained_token_ratio` and `relative_flops_proxy` (lower is better)
- **Run**: use the same retained-token budget and benchmark artifact for all compared methods

## Ablation: controlled_token_pruning
Tests whether the result improves over content-agnostic and salience-only token retention baselines across the controlled retention-ratio sweep.
- **Metric**: `semantic_retention_score` gap over `uniform` and `attention_only` (higher is better)
- **Run**: run `bash scripts/reproduce.sh` to regenerate the default baselines and proposed-method artifact
