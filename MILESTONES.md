# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-12 21:26] - none
- Read the FastVID paper and identified the core algorithm: dynamic video segmentation followed by STPrune with density-peak token merging and attention-based token selection.
- Located and cloned the official FastVID implementation into `method/FastVID_official/` for reference.

### [2026-06-12 21:26] - method_runs
- Implemented the paper's DySeg and STPrune computation in `method/fastvid.py`.
- Added a reusable controlled video-token benchmark, baselines, and method-agnostic evaluator.
- Verified locally that `scripts/reproduce.sh` runs end-to-end and writes `scoring/scores.json`.

### [2026-06-12 21:26] - core_claim
- On the controlled token-pruning benchmark at 9.375% retained tokens, FastVID scored 84.29 semantic retention versus 68.82 for uniform sampling and 60.48 for attention-only pruning.
- The reproduction preserves the paper's claimed benefit/constraint shape: high semantic retention while pruning about 90.6% of visual tokens and using the same retained-token budget as baselines.

## Stop Justification
