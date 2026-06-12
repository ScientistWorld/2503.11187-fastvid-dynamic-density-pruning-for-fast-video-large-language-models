# Reproduction Milestones

**Current: core_claim_plus**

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

## Stop Justification
- Completed at milestone `core_claim_plus`. Higher milestones would require full Video LLM inference on large video QA benchmarks and model weights, which is beyond the lightweight core-claim environment completed here.
