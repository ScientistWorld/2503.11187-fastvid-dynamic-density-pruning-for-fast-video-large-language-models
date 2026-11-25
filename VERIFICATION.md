# Verification Report

> **Iteration 12 (final hardening) rebuilt the gym on real video QA**: the frozen LLaVA-OneVision-7B answers held-out VideoMME, MVBench and MLVU questions from the compressed video tokens (see `HARDENING.md`, `briefing/`, `scoring/`). Everything below describes earlier iterations.


## Initial Assessment

The workspace already reflected the previous `core_claim_plus` milestone. The active gym scores cover a controlled video-token pruning benchmark, with archival paper-reported full video-QA numbers kept separately for context. The evaluator reads output artifacts rather than solution code, `eval/` does not import from `method/`, and the train/test split artifacts are present with matching method keys.

## Issues Found

- Minor: `action.yaml` still contained the prior validation-submit action. It needed to be switched to the final done signal after verification.
- Minor: the controlled benchmark reference was explained in the experiment description, but lacked an explicit `notes` field documenting why these calibration values are not paper-reported numbers.
- Minor: high-level scoring docs used one implementation-flavored comparison label. This was not a functional scoring bug, but it was unnecessarily specific for future from-scratch agents.
- Note: the active reproduced benchmark is scaled down from full Video LLM QA to controlled token artifacts. This is documented and is the main reason the milestone remains `core_claim_plus` rather than a higher paper-table milestone.

## Fixes Applied

- Added an explicit `notes` field to `scoring/reference.json` for the controlled scaled benchmark.
- Softened method-agnostic and high-level scoring documentation in `scoring/EXPERIMENTS.md` and `scoring/TARGETS.md`.
- Updated `PROGRESS.md` and `MILESTONES.md` to reflect the final verification status.
- Updated `action.yaml` to signal final completion at `core_claim_plus`.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can compare against the reproduced artifacts, and from-scratch agents can use the problem, data, and evaluation contract without needing the paper method. The scoring rubric rewards semantic preservation under fixed token-budget and compute-proxy constraints, rather than matching paper values or wall-clock speed.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: controlled token benchmark rather than full video QA
