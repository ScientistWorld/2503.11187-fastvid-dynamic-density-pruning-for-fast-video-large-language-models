# Hardening verification for the video-QA gym (iteration 12)

* `cases.py` - shortcut cases and hand-written rules, each a method command with the standard contract.
* `manifests/` - manifests of the train-selection grid (`v_*`), the weaker variant (`w_fixedseg`),
  the reference rerun and the shortcut cases (`case_*`).
* `results/` - score files written by the hidden test and the train evaluator:
  * `scores_test_ref.json`, `scores_train_ref.json` - reference set (FastVID + baselines), final code (job 3);
  * `scores_test_cases.json` - variants, rerun and shortcuts through the hidden test, final code (job 3);
  * `train_variants_final.json` - the better and weaker variants on train, final code;
  * `full_test_tokens.json`, `full_train_tokens.json` - the unpruned model (job 1);
  * `job1_*`, `job2_*` - the earlier runs with the sparse-merge evaluator (train selection grid, first
    reference runs, first shortcut pass, no-method case).
* `summarize.py` -> `summary.json` - ranks (full / valid / pair cohorts) and paired-bootstrap
  differences to the reference over identical held-out questions (needs the per-question dumps under
  `tmp/`, which are not committed).
* `make_reference.py` - writes `scoring/reference.json` from `results/`.

The commands of each job are in the git history of `scripts/run.sh`; `HARDENING.md` has the numbers.
