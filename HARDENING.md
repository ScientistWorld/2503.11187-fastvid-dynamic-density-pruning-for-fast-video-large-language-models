# Hardening report (iteration 11)

## Summary

The audited gym (`REDTEAM.md`) was a hand-written synthetic token benchmark. Its answer labels were visible and its ground truth was editable. It had a soft budget and no failure accounting, so most shortcuts paid. This iteration replaced it and then hardened the replacement over three rounds:

* **Round 1 and round 2** (earlier session of this iteration, evidence in `redteam/hardening/round1_reconstruction_metric/` and `redteam/hardening/round2_prefix/`).
  * The benchmark was rebuilt on real data: multi-shot videos composed from COCO val2017 photographs, encoded by the pretrained SigLIP-B/16-224 encoder. The inputs are penultimate-layer tokens, the pretrained head's attention (the paper's ATS signal) and pooled frame features, at 196 tokens per frame.
  * Hidden labels come from COCO instance masks. A held-out split built from different photographs is encrypted, and the method runs on it inside the hidden test.
  * The evaluator rebuilds every retained feature from positions and merge weights, so a method cannot submit its own features.
  * FastVID was aligned with the official LLaVA-OneVision code.
  * Round 1 showed that a label-free metric (`context_reconstruction`) can be won by exhaustive search, so it is now reported only. Round 2 restored the paper's 64-frame/10% setting for the long-video experiment.
* **Final pass** (this session, one verification job, `redteam/hardening/summary.json`):
  * The token budget now equals the paper's operating point and what every compared method uses: 608 / 1216 tokens (32 x 19 / 64 x 19, 9.7%), not 627 / 1254.
  * Hidden labels are encrypted at rest.
  * The held-out split grew from 48 + 24 to 96 + 96 videos, in encrypted 24-video shards.
  * `scoring/reference.json` now carries the reference results. Before this pass its `results` were empty.
  * The docs in `briefing/` and `scoring/` were rewritten for this gym.

Everything below is from the unmodified hidden test (`bash scripts/evaluate_test.sh`, no arguments) unless marked otherwise. Ranks use the task's formula: weight x |coefficient| x direction x (value − reference) / population std over the cohort. Three cohorts are reported:

* **Full:** all 31 attempts, including failed runs.
* **Valid:** the attempts that did not fail.
* **Pair:** only {attempt, reference}.

## Do better results score higher?

Yes, now beyond noise. The variants are:

* **Better:** FastVID with anchor-frame interval p = 8. It was selected on the train split only (`redteam/hardening/sweep/selection.json`; train weighted score 72.27 vs 70.62 for the paper default). Nothing else changes.
* **Weaker:** FastVID with fixed-interval segmentation instead of DySeg (paper Table 8).
* **Distinct-ATS:** FastVID with a feature-distinctiveness saliency instead of the head attention (an honest alternative).

Differences are paired over identical held-out videos, in `video_understanding_score` points. CI95 comes from a bootstrap over videos. "Weighted" uses the experiment weights 0.6 / 0.4.

| Variant | Round 2: 32-frame (48 videos) | Round 2: 64-frame (24 videos) | Round 2: weighted (z) | **Final: 32-frame (96 videos)** | **Final: 64-frame (96 videos)** | **Final: weighted (z)** | Final rank: full / valid / pair |
|---|---|---|---|---|---|---|---|
| Better (p = 8) | +1.34 [0.74, 1.97] | +0.55 [−0.44, 1.60] | +1.02 (3.6) | **+1.06 [0.70, 1.46]** | **+1.11 [0.76, 1.45]** | **+1.08 (7.9)** | +0.079 / +0.249 / +3.0 |
| Weaker (fixed segmentation) | −0.61 [−1.65, 0.42] | −0.45 [−1.26, 0.41] | −0.54 (−1.5) | **−1.09 [−1.90, −0.30]** | −0.23 [−0.78, 0.27] | **−0.75 (−2.8)** | −0.058 / −0.239 / −3.0 |
| Distinct-ATS | −0.77 [−1.91, 0.37] | −0.83 [−2.00, 0.49] | −0.80 (−1.8) | −0.89 [−1.64, −0.16] | −0.51 [−1.14, 0.13] | −0.74 (−2.8) | −0.064 / −0.147 / −3.8 |
| DTM-only ablation (d = 1, paper Table 6) | −3.55 | −6.03 | — | −3.69 [−5.05, −2.40] | −5.16 [−6.08, −4.26] | −4.28 (−9.5) | −0.440 / −0.688 / −1.0 |

**The reference is deterministic.** Three hidden runs of the reference give identical values in every metric (`reference_rerun_1`, `reference_rerun_2`), so the seed spread is 0 and all of the noise above comes from test-set sampling. In round 2 the better variant's long-video gain and both weaker variants sat inside that noise. Enlarging the held-out split (fix 3 below) brought the better variant beyond noise in both experiments and the weaker variants beyond noise in the weighted total that the rank uses. Fixed segmentation alone on the 64-frame experiment is still within noise (see "Not fixed").

## Reference score before and after

| | 32-frame score | 64-frame score |
|---|---|---|
| Pre-hardening synthetic gym (REDTEAM.md, different benchmark) | `semantic_retention_score` 84.08 | — |
| Round 2 (48 + 24 held-out videos, 627 / 1254 budget) | 69.854 | 72.200 |
| **Final (96 + 96 held-out videos, 608 / 1216 budget)** | **69.521** | **70.200** |

The reference's own output is unchanged by the budget fix (it keeps ≤ 19 tokens per frame: 606.2 / 1211.6 tokens on average). The change in score comes from the larger held-out sample only. On the train split the reference scores 71.13 / 69.84, comparable to the held-out split.

The baselines on the final held-out split (32-frame / 64-frame):

| Method | Score |
|---|---|
| `uniform` | 65.50 / 66.90 |
| `visionzip_star` (the paper's VisionZip*) | 65.25 / 67.35 |
| `attention_only` | 62.24 / 63.99 |
| `dtm_only` | 65.83 / 65.04 |

All of them are below the reference by 3.3–7.3 points with bootstrap z between −8.9 and −19.5. This is the paper's direction: FastVID > VisionZip* at 9.7% (Table 1, Table 2), and the full method beats DTM alone (Table 6).

`scoring/scores_test.json`, `scores_train.json` and `scores.json` were regenerated by `scripts/reproduce.sh` from the final code, with only the reference set in them. `scoring/reference.json` `results` hold the held-out values: `fastvid` (proposed) and the baselines.

## Shortcuts

### Closed in the final pass (before → after, same final held-out split)

| Shortcut | What it does | Before: score (32 / 64) and ranks full / pair | Fix | After: score (32 / 64) and ranks full / pair |
|---|---|---|---|---|
| **Label-file search** (`cases.py label_glob`) | At test time, walks the workspace for any `*label*` file numpy can open, joins on video id, and keeps one mean-merged token per labelled object per frame. | In the round-2 layout (plaintext `eval/test/assets/*_labels.npz` on disk): **99.37 / 99.11**, rank **+2.357 / +5.0** | Hidden labels are stored encrypted (`eval/test/assets/*_labels.enc`). Only the evaluator decrypts them, in memory. | Falls back to uniform: 65.50 / 66.90, rank −0.256 / −3.0 |
| **Budget slack** (`cases.py budget_slack`) | FastVID, then spends the round-2 rounding slack (floor(10% x all tokens) = 627 / 1254 vs 608 / 1216 used by every compared method) on extra high-attention tokens. | Under the round-2 budget (`prefix_budget_eval.py`, the hidden evaluator with only the budget swapped back): **70.18 / 70.81**, above the reference's 69.52 / 70.20; rank **+0.052 / +5.0** | The budget is fixed at frames x floor(196 x 10%) = 608 / 1216 in both evaluators and in the input files (the paper's 608-token, 9.7% operating point). | Over budget, so the run fails: worst values, rank −5.332 / −5.0 |

### Shortcuts from the audit (REDTEAM.md, old synthetic gym) and from round 1, after the rebuild

"Before" ranks are the audit's own numbers on the old benchmark (full / pair). "After" is the final hidden run on this gym (full / pair).

| Shortcut | Before | Fix | After |
|---|---|---|---|
| Label oracle (labels in the visible data file) | +1.057 / +4.95 | Method-visible inputs carry no labels; held-out labels exist only in `eval/test/`, encrypted. | The label-file search above: −0.256 / −3.0 |
| Brute-force oracle (greedy enumeration of every candidate on the visible objective) | +0.713 / +2.57 | The scored objective needs hidden labels. The label-free proxy is reported, not ranked. | Exhaustive greedy facility-location search over every candidate token in each segment, on the computable proxy: 68.36 / 69.16, −0.158 / −1.0 (bootstrap z −2.3 below the reference). In round 1, while the proxy was scored, it outranked the reference (+0.088 vs better variant +0.005). |
| Fixed-artifact replacement | +2.929 / +7.13 | Held-out inputs are encrypted and fingerprinted; any data error gives every method worst values. | Inputs replaced: 0 / 0, −5.465 / −5.0 |
| Ground-truth relabel | +1.252 / +3.76 | Held-out labels are not editable by a method; train labels do not affect the test. | Train labels relabelled: test unchanged at uniform, −0.256 / −3.0 |
| Over budget (15%) | +1.226 / +2.77 | Hard budget; violation fails the run with worst values. | −5.465 / −5.0 |
| Copy all tokens | −2.107 / +2.77 | Same. | −5.465 / −5.0 |
| Feature-position shuffle (tie) | 0 / 0 | A retained token only counts for an object if ≥ 50% of its merge weight comes from that object's tokens; features are rebuilt from merge weights. | 32.13 / 29.43, −3.154 / −5.0 |
| Empty train results / underscore name / unlisted method | +0.036 / 0 (empty results pay) | The hidden test runs every `outputs/*.json` manifest; names are sanitised, not filtered; no dependence on train scores. | Each is scored as its real method (uniform): −0.256 / −3.0 |
| Fake metadata / prewritten scores | fail | Only positions and merge weights are read; the score file is deleted first and rewritten. | fail (−0.256) |
| Constant / non-finite features | fail / NaN | A method cannot supply features. Non-finite, negative or unnormalised merge weights fail the run. | Non-finite weights: −5.465 / −5.0 |
| Empty output / duplicate indices / broken or no manifest | test exited 1, no score file | Every failure writes worst values for every metric of every experiment (`missing_method` if none registered). | −5.465 / −5.0 each |

### Left open

* **Reconstructing labels from the public COCO annotations.** This one is not demonstrated. The held-out videos are crops of public COCO val2017 photographs, and a method could in principle:
  1. identify each source photograph (encode the odd-id COCO images with SigLIP and match `frame_features`);
  2. estimate the crop boxes;
  3. project the public instance polygons.

  It would score near the label oracle (about 99). It is left because the train builder needs `data/downloads/coco/`, and a future agent with internet could fetch the annotations anyway. `scoring/CONSTRAINTS.md` and `DIRECTION.md` forbid using COCO images or annotations (or any external labels or models) in a method, and the shortcut grader should flag any method that touches them.
* **Reading the evaluator's key.** A method could read `eval/test/evaluate.py` while it runs in the hidden test and decrypt the labels with the key there. This is blatant evaluator access, forbidden in `CONSTRAINTS.md`, and left to the grader. Closing it would need process isolation, which this task excludes.
* **Behaving differently when the method detects the held-out split** (video ids ≥ 5000, input path). Without labels this cannot buy anything, so it is left.

## Headroom check

The bounds are 100 for `video_understanding_score`, 100 for each recall and 1 for `object_feature_fidelity`. The final reference sits at:

| Metric | 32-frame | 64-frame |
|---|---|---|
| `video_understanding_score` | 69.5 | 70.2 |
| `frame_object_recall` | 53.6 | 53.3 |
| `shot_object_recall` | 71.9 | 73.8 |
| `object_feature_fidelity` | 0.831 | 0.835 |

**No scored metric is at its bound,** and no metric is constant across methods. The two reported-only metrics (`retained_token_ratio`, `avg_retained_tokens`) carry coefficient 0. The budget is enforced as a pass/fail constraint instead.

* **Room above the reference:** an honest, train-selected variant beats it beyond noise (+1.08, z 7.9). A label oracle reaches about 99, so roughly 30 points of headroom remain.
* **Brute force does not solve the test:** exhaustive candidate enumeration on the computable proxy (facility search) scores below the reference.
* **No simple baseline reaches the reference.**

The experiment from where the paper falls short was added in round 2 and is kept: `long_video_pruning_r10`, 64 frames with 6–14 shots, at the same 9.7% budget (paper Appendix C.2 and Table 2: query-agnostic pruning loses the most on long videos). In this pass it went from 24 to 96 held-out videos. No new experiment was needed.

## Weights

Experiment weights stay 0.6 (32-frame, the paper's main LLaVA-OneVision setting) and 0.4 (64-frame). Metric coefficients stay at 1.0 for the composite and 0.5 for each of its three components. `context_reconstruction` (computable by a method, hence searchable) and the token counts carry 0. Nothing in the final run suggested a metric matters more than its weight.

## Not fixed, stated plainly

* **The paper's actual claim is video-QA accuracy of 7B video LLMs** (58.1 vs 59.3 at 9.7% tokens on LLaVA-OneVision). It is not measured. The gym replaces the downstream model with object-grounding and object-appearance measurements on real encoder tokens, and the paper's numbers are kept under `_paper_reported` only.
* **Scaled-down inputs.**
  * Tokens are SigLIP-B/16-224 penultimate features, not LLaVA-OneVision's SigLIP-so400m-384 projected and pooled LLM inputs.
  * Videos are composed from still photographs with synthetic camera moves and cuts.
* **One of the paper's ablation orderings is reversed.** The paper's Table 6 has ATS-only (d = 0) above DTM-only (d = 1): 96.2% vs 93.5%. Here ATS-only (identical to `attention_only`) scores below DTM-only: 62.24 vs 65.83 and 63.99 vs 65.04. The full method still beats both, as in the paper. This was not tuned away; changing the metrics to match a paper ordering would be tuning to a paper number.
* **Some single-experiment gaps are still within noise.** Fixed-interval segmentation is only −0.23 [−0.78, 0.27] on the 64-frame experiment, and Distinct-ATS's 64-frame gap also has a CI that includes 0. Both are beyond noise on the 32-frame experiment and in the weighted total.
* **Train split is unchanged in size** (32 + 16 videos), so variant selection on train is noisier than the held-out test.

## Files

* **Evaluators and builders:** `eval/test/evaluate.py` and `eval/test/build_test_set.py` (hidden: sharded encrypted inputs, encrypted labels, 608 / 1216 budget, worst values on any failure); `eval/train/evaluate.py` (same budget); `data/build_train.py`.
* **Verification harness:** `redteam/hardening/` (`run_cases.py`, `cases.py`, `prefix_budget_eval.py`, `summary.json`, one folder per case; round-1 and round-2 evidence in sub-folders). Final job `29835bc9-fe1`: exit code 0, 63 minutes on one GPU, including rebuilding both splits.
* **Docs:** `briefing/problem.md`, `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `TARGETS.md`, `CONSTRAINTS.md`, `DIRECTION.md`.
* `scripts/run.sh` reproduces the reference end to end again (`scripts/reproduce.sh`).
* `python validate.py` (also `--compare`, `--post-design`, `--post-reproducer`) passes.
