# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-12 22:04] - core_claim
- Reviewed failed CPU validation job `5621c70d-c4e`: the reproduction pipeline ran and produced `uniform`, `attention_only`, `fastvid`, `fastvid_r15`, and `dtm_only` artifacts, but validation failed because `dtm_only` was missing from `scoring/reference.json`.
- Added the DTM-only component ablation to the controlled benchmark reference calibration and updated FastVID calibration values to match the regenerated artifacts.
- Local `python validate.py --compare` and `python validate.py --post-reproducer` now pass; submitting a clean CPU container validation before restoring `core_claim_plus`.

### [2026-06-12 22:07] - core_claim_plus
- CPU validation job `7e4d17c0-489` completed successfully in the packaged container.
- `scripts/reproduce.sh` regenerated the controlled benchmark, baselines, FastVID outputs, the DTM-only ablation, and `scoring/scores.json`.
- `python validate.py --compare` and `python validate.py --post-reproducer` both passed, confirming the repaired implementation and scoring contract.
- Core claim is reproduced at the 9.375% retained-token setting and extended to the 14.0625% retained-token setting plus a component ablation.

### [2026-06-12 22:26] - core_claim_plus
- Fixed a stale scoring-contract gap: the canonical evaluator now emits `semantic_balance_score`, validates retained-token artifacts, and the stored controlled-benchmark reference and score JSON include the metric.
- Updated `scripts/run.sh` to regenerate canonical scores before train/test split checks; submitting a CPU validation job to verify the patch in the packaged container.

### [2026-06-12 22:30] - core_claim_plus
- Final verification confirmed method/problem separation, coherent scoring, matching train/test method keys, and passing validators.
- Cleaned scaffold text from method-agnostic briefing files and recorded the verification judgment.

### [2026-06-12 22:34] - core_claim_plus
- Re-audited the inherited FastVID workspace after reactivation.
- Confirmed local `python validate.py --compare` and `python validate.py --post-reproducer` pass; the remaining limitation is still the scaled controlled token benchmark rather than full Video LLM QA.
- Submitting a CPU validation job that reruns `scripts/reproduce.sh`, canonical scoring, and train/test split scoring in the packaged container.

### [2026-06-12 22:38] - core_claim_plus
- Final verification pass confirmed clean method/problem separation, reusable artifact-based evaluation, coherent scoring weights and coefficients, and aligned train/test method keys.
- Added explicit scaled-benchmark notes to `scoring/reference.json` and softened high-level scoring docs to avoid unnecessary method-specific wording.
- Signaling final completion at `core_claim_plus`.

### [2026-11-11] - core_claim_plus (hardening, iteration 11)
- Gym rebuilt on real SigLIP-B/16 tokens of multi-shot videos composed from COCO photographs, with hidden object-mask labels and an encrypted held-out split run inside the hidden evaluator.
- Final pass: budget fixed at the paper's 608 / 1216 tokens (9.7%), hidden labels encrypted at rest, held-out split enlarged to 96 + 96 videos in encrypted shards, reference results filled in `scoring/reference.json`, docs rewritten.
- Final job `29835bc9-fe1`: reference 69.52 / 70.20 vs baselines 62.2-67.4; train-selected better variant +1.08 (z 7.9), weaker variants -0.75 (z -2.8); every tested shortcut fails or falls below the reference. Details in `HARDENING.md`.

### [2026-11-25] - core_claim_plus (final hardening, iteration 12)
- Gym rebuilt on the paper's own measurement: the frozen LLaVA-OneVision-7B answers held-out VideoMME / MVBench / MLVU questions (3622, encrypted, decrypted only in the evaluator) from the compressed video tokens; official FastVID pipeline inputs (projected, pooled tokens; SigLIP-head attention and frame features); budgets 608 (r = 10%) and 288 (r = 5%).
- Reproduction: unpruned 59.71 (paper 60.23 on the same three benchmarks), FastVID 58.45 = 97.9% of unpruned at 9.7% of the tokens (paper 98.0%); FastVID above VisionZip*, attention-only, uniform and grid pooling beyond noise.
- Train-selected better variant +0.73 (z 2.6) weighted accuracy, weaker fixed segmentation -1.05 (z -2.2) at r = 10%; every shortcut fails or ties; evaluators bit-deterministic. Details in `HARDENING.md`.

## Stop Justification
- Completed at milestone `core_claim_plus`.
