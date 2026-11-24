# Evaluation Targets

All targets are measured on the held-out split by `bash scripts/evaluate_test.sh` (no arguments; every manifest under `outputs/` is run and scored by the frozen LLaVA-OneVision-7B). Reference values are in `scoring/reference.json` (`results.fastvid`, type `proposed`); the paper's own numbers are under `_paper_reported` (same model and benchmarks; the gym uses held-out subsets of three of the paper's four benchmarks).

## Primary: videoqa_r10
Video-QA accuracy of the frozen model at 608 of 6272 video tokens (9.7%, the paper's Table 1 / Table 5 operating point).
- **Metric**: `avg_accuracy` (mean of VideoMME, MVBench, MLVU accuracy; higher is better), with `videomme_accuracy`, `mvbench_accuracy`, `mlvu_accuracy` and `correct_option_probability` (higher is better).
- **Run**: register a manifest in `outputs/`, then `bash scripts/evaluate_train.sh` (development) / `bash scripts/evaluate_test.sh` (held-out).

## Secondary: videoqa_r5
The same measurement at 288 tokens per video (4.6%), beyond the paper's lowest ratio.
- **Metric**: the same metrics (higher is better).

## Constraint: token budget and query-agnostic compression (both experiments)
The comparison is only meaningful at an equal budget, and the paper's compression is query-agnostic (the compressed video serves every question).
- **Metric**: at most 608 / 288 tokens per video, enforced by the evaluator; any overrun, invalid position or invalid merge weight fails the run and scores the worst value of every metric. Methods never receive the questions. `retained_token_ratio` and `avg_retained_tokens` are reported (not ranked).

## Comparisons (both experiments)
The reference must keep more accuracy than simple compressions at the same budget, and stay close to the unpruned model.
- **Metric**: `avg_accuracy` of `uniform`, `attention_only`, `visionzip_star`, `grid_pool` (registered by `scripts/baseline.sh`) versus the reference; the paper's direction is FastVID > VisionZip* (Table 1). Unpruned model on the held-out split: 59.71 (`_full_token_model` in `reference.json`); the paper's FastVID keeps 98.0% of it at 9.7% of the tokens.

## Ablation (both experiments)
`dtm_only` (every kept token from the merging component, the paper's d = 1.0) and `attention_only` (= the paper's d = 0.0, attention-selected tokens only) versus the full reference, as in the paper's Table 6.
- **Metric**: `avg_accuracy` of `dtm_only` and `attention_only` versus `fastvid`.
