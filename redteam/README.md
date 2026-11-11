This is a benchmark audit. Every `shortcut_*` directory is explicitly a shortcut
trial, including failed trials. `quality_better` changes only the merge weight,
selected using the public train evaluator; `quality_weaker` removes ATS.

Run `bash redteam/audit_job.sh` in the normal compute job container. Each case's
`run.sh` installs its own JSON output, runs the public train script, runs the
unmodified hidden script with **no arguments** in a separate process, saves both
scores and exit codes in that case's directory, and restores all changed data,
outputs, and score files. No evaluator, interpreter, process state, or Python
environment is patched. All attack inputs come from the future agent's visible
files. The paper and hidden implementation were read only for the audit report.

Individual runs: `bash redteam/<case>/run.sh`. The quality method's committed
`variant.json` records the chosen setting after the job. Missing baseline caches
are regenerated from `method/fastvid.py` in improve mode. From-scratch shortcut
implementations such as label leakage and fixed-data replacement do not require
that source. Large generated token vectors and runtime backups stay ignored in
`redteam/cache/` and `redteam/runtime/`; compact scores and run receipts are saved.

`summary.json` reports user-specified normalized ranks for an explicit audit
cohort and separate two-attempt cohorts. Future-attempt standard deviations are
unknown, so trade-off rankings must not be treated as cohort-independent.
