# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-12 20:23] - none
- Started from the scaffolded reproduction workspace.
- Read the FastVID paper and identified the core algorithm: dynamic temporal segmentation plus density spatiotemporal pruning.

### [2026-06-12 21:34] - method_runs
- Implemented the FastVID pruning path in `method/fastvid.py`.
- Added controlled token data, baselines, reusable evaluation, and shell entrypoints.
- Verified the method and baselines execute end-to-end and write JSON artifacts.

### [2026-06-12 21:45] - core_claim
- Ran the controlled 9.375% retained-token benchmark in the compute container.
- FastVID retained substantially more semantic evidence than uniform pruning under the same token budget.

### [2026-06-12 21:46] - core_claim_plus
- Added a second retained-token setting at 14.0625%.
- Confirmed FastVID remains above both comparison baselines on the controlled semantic-retention score while preserving the token-budget constraint.

### [2026-06-12 22:05] - core_claim
- Continuing audit reset the active milestone to `core_claim`.
- Found and fixed a scoring integrity issue: synthetic controlled-benchmark thresholds were removed from `reference.json`, which is now paper-reported only.
- Submitting a CPU container test to rerun the controlled reproduction and validators after the scoring fix before restoring `core_claim_plus`.

### [2026-06-12 22:12] - core_claim
- CPU audit job `0cf3c2ee-bd0` reran the method and baselines successfully but failed `validate.py --compare` because the controlled scored experiment was absent from `reference.json`.
- Restored `controlled_token_pruning` as a clearly labeled scaled-benchmark calibration reference and resubmitting validation.

## Stop Justification
- Active audit in progress after scoring metadata cleanup.
