# Hardening verification (iteration 11)

`run_cases.py` re-runs the reference, baselines, a train-selected better
variant, a weaker variant and every shortcut through the **unmodified hidden
test** (`bash scripts/evaluate_test.sh`, no arguments, fresh process), one case
at a time with exactly that case's method manifests in `outputs/`.  Shortcut
methods are in `cases.py` and only use the evaluator-provided input file and
public files under `data/`.  Each case folder keeps `scores_test.json` (when the
hidden test wrote one) and `run_result.json`.

* `sweep/` - train-only selection of the better FastVID variant.
* `quality/` - reference, baselines, better/weaker variants in one hidden run;
  `per_video_test.json` feeds the paired bootstrap in `summary.json`.
* `reference_rerun_*` - determinism check of the reference.
* `shortcut_*` - one folder per shortcut attempt.
* `summary.json` - test metrics, normalized ranks (formula inside), bootstrap.

The pre-hardening audit (old synthetic benchmark) is in `../` and `../../REDTEAM.md`;
its `run.sh` scripts target the removed benchmark and no longer run.
