# Evaluation

## Metrics

The original paper reports downstream video QA accuracy on MVBench, LongVideoBench, MLVU, and VideoMME, along with retained token ratio, theoretical TFLOPs, and hardware-dependent latency. This gym uses a controlled token-artifact benchmark to evaluate the same benefit/constraint trade-off without requiring full video LLM inference.

Benefit metrics:
- `semantic_retention_score`: weighted composite of detail recall, context coverage, transition coverage, and feature reconstruction.
- `semantic_balance_score`: minimum independent semantic sub-score, used to penalize methods that ignore one evidence type.
- `salient_token_recall`: recall of sparse important-token labels.
- `context_label_coverage`: coverage of broad context labels among retained non-salient tokens.
- `transition_boundary_recall`: fraction of transitions represented on both sides.
- `weighted_reconstruction_cosine`: salience-weighted token-feature reconstruction quality.

Constraint metrics:
- `retained_token_ratio` and `avg_retained_tokens`: token budget used by the artifact.
- `pruned_token_ratio`: amount of token reduction achieved.
- `relative_flops_proxy`: machine-independent quadratic proxy for attention compute.

## Evaluation Protocol

A method writes one JSON artifact per variant under `outputs/`. Each artifact must contain a `method` name and a `videos` list with retained token indices and retained or merged feature vectors for each video id. Run `bash scripts/evaluate.sh` to score all artifacts, or pass explicit artifact paths to score a subset.

Evaluation reads only `data/` and `eval/`; it does not import solution code. This lets future methods use the same output contract without depending on the reproduced implementation.

## Baselines and Targets

`scoring/reference.json` includes paper-reported LLaVA-OneVision numbers for context and controlled benchmark calibration values for the active gym. `scoring/scores.json` contains the reproduced active benchmark results. Future work should improve semantic retention at the same retained-token budget rather than increasing the number of retained tokens.
