# Reproduction Milestones

**Current: core_claim_plus**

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

### [2026-06-12 21:35] - core_claim
- Audited the inherited workspace and confirmed the method implementation contains the paper's DySeg, attention selection, density-peak anchor selection, assignment, and aggregation computation rather than a surrogate.
- Fixed scoring deliverable issues by adding paper-reported LLaVA-OneVision reference numbers, clearly labeling the controlled benchmark target values, making evaluation accept arbitrary output JSON artifacts, and cleaning scaffold text from scoring docs.
- Local structural validation passes; a CPU container smoke job is being submitted to rerun reproduction and validation with the packaged dependencies.

### [2026-06-12 21:37] - core_claim
- CPU test job `5b718c6c-7ab` completed with exit code 0.
- The packaged container reran `scripts/reproduce.sh`, wrote fresh outputs and `scoring/scores.json`, and passed both `python validate.py --compare` and `python validate.py --post-reproducer`.
- Added a second controlled retention setting at 15% for the next job; the milestone remains `core_claim` until that expanded run finishes.

### [2026-06-12 21:43] - core_claim_plus
- CPU test job `0f2cdad8-b67` completed with exit code 0.
- The packaged reproduction now evaluates FastVID and two baselines at both 9.375% and 14.0625% retained-token settings, and both `python validate.py --compare` and `python validate.py --post-reproducer` pass.
- At 14.0625% retained tokens, FastVID scored 93.45 semantic retention versus 91.88 for attention-only pruning and 69.93 for uniform sampling, while holding the same retained-token and FLOPs-proxy constraints as the baselines.

## Stop Justification

Stopping at `core_claim_plus`: the actual FastVID pruning computation is implemented, packaged, and validated on a controlled benchmark plus a second retained-token setting. Higher milestones would require full Video LLM integration with large model weights and real video QA benchmark inference, which is outside this lightweight reusable environment.
