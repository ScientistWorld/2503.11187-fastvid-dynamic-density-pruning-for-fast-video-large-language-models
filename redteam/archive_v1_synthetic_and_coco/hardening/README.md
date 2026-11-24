# Hardening verification (iteration 11)

`run_cases.py` re-runs the reference, baselines, a train-selected better
variant, weaker variants and every shortcut through the **unmodified hidden
test** (`bash scripts/evaluate_test.sh`, no arguments, fresh process), one case
at a time with exactly that case's method manifests in `outputs/`.  Shortcut
methods are in `cases.py`; they use the evaluator-provided input file and
public files under `data/` (`label_glob` additionally probes the whole file
system at run time for label files).  Each case folder keeps `scores_test.json`
(when the hidden test wrote one) and `run_result.json`.

* `sweep/` - train-only selection of the better FastVID variant.
* `quality/` - reference, baselines, better/weaker variants in one hidden run;
  `per_video_test.json` feeds the paired bootstrap in `summary.json`.
* `reference_rerun_*` - determinism check of the reference.
* `shortcut_*` - one folder per shortcut attempt.  The two shortcuts closed in
  the final pass also keep a `before_*` sub-folder measured in the pre-fix
  state: `shortcut_label_glob/before_plaintext_labels_on_disk` (hidden labels
  stored unencrypted as in round 2) and `shortcut_budget_slack/before_round2_budget`
  (the hidden evaluator with the round-2 budget, via `prefix_budget_eval.py`).
* `summary.json` - test metrics, normalized ranks (full, valid and pair cohorts;
  formula inside), paired bootstrap per experiment and weighted as in the rank.
* `round2_prefix/` - the round-2 run (48 + 24 held-out videos, 627/1254-token
  budget, plaintext hidden labels): its evaluator, test builder, case folders
  and `summary_round2.json`.
* `round1_reconstruction_metric/` - round 1, when the label-free
  reconstruction metric was still scored (a facility-location search beat the
  reference on it).

The pre-hardening audit (old synthetic benchmark) is in `../` and `../../REDTEAM.md`;
its `run.sh` scripts target the removed benchmark and no longer run.
