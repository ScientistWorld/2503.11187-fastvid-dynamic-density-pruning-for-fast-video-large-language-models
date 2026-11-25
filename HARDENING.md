# Hardening report (iteration 12, final)

## Summary

`REVIEW.md` found the iteration-11 gym (object grounding on COCO-composed videos) to be a proxy for the paper's claim. It asked for two things:

1. Score the pruners by a real video LLM's answer accuracy on held-out questions from the paper's benchmarks, at the paper's retention ratios.
2. Recheck the ATS-only versus DTM-only ablation order.

This iteration rebuilt the gym on the paper's own measurement:

* **Scoring model.** The frozen **LLaVA-OneVision-7B** (`llava-hf/llava-onevision-qwen2-7b-ov-hf`, fp16, the paper's model at its paper size) answers **held-out multiple-choice questions** from **VideoMME, MVBench and MLVU-dev** from the compressed video tokens. Prompts are the lmms-eval ones the paper uses. The answer is the option letter with the highest logit.
* **Pipeline.** It is the official FastVID / LLaVA-NeXT pipeline:
  * method inputs: 32 uniformly sampled frames; the SigLIP-so400m penultimate layer, then the projector, then bilinear 2x2 pooling, giving 196 tokens of 3584 dimensions per frame;
  * the original SigLIP head supplies the [CLS] attention and the global frame features;
  * kept tokens are fed at their original RoPE position ids, with the video newline token after them.
* **Split** (`eval/test/make_split.py`, seeded, by video):
  * held-out: 2377 videos and 3622 questions (VideoMME 432 videos / 1296 questions, MVBench 19 tasks / 1495, MLVU 471 / 831);
  * public train: 606 videos and 916 questions.
* **What lives in `eval/test/`.** Held-out frames are encrypted shards, built from videos under `eval/test/downloads/`. Held-out questions and answers (`eval/test/assets/test_questions.enc`) are decrypted only in the evaluator's memory. Methods never see a question, so compression is query-agnostic, as in the paper.
* **What the hidden test does.**
  * It runs every manifest on the hidden inputs and encodes the frames itself.
  * It checks the frames against a fingerprint and the model files against pinned sha256 hashes.
  * It validates the method's `.npz` output: positions plus convex merge weights. It rebuilds every kept token itself and scores every question.
  * Any failure gives worst values for every metric.
* **Two experiments, same videos:**
  * `videoqa_r10`: at most 608 tokens per video (9.7%, the paper's Table 1 / 5 operating point), weight 0.6;
  * `videoqa_r5`: at most 288 tokens per video (4.6%, the headroom experiment), weight 0.4.
* **Evaluators made bit-deterministic.** Jobs 1–2 used a CUDA sparse matmul to rebuild merged tokens, which flipped 3–8 of 3622 answers between identical runs (FastVID gave 58.41–58.58). A dense fp32 GEMM replaced it, and a rerun of the reference is now identical on all 3622 × 2 per-question records.

Every number below is from the unmodified hidden test (`python eval/test/evaluate.py`, the same code as `bash scripts/evaluate_test.sh` plus a per-question dump) with the final code (job `37c6385c-1e3`), unless marked as job 1 or job 2.

* Raw files: `redteam/videoqa/results/`.
* Summary with ranks and paired bootstraps: `redteam/videoqa/summary.json`, produced by `redteam/videoqa/summarize.py`.
* Ranks use the task's formula: the sum over experiments of weight × the sum over metrics of |coefficient| × (value − reference) / std over the cohort, in each metric's better direction. Three cohorts are reported:
  * **full**: all 24 attempts;
  * **valid**: the attempts that did not fail;
  * **pair**: just {attempt, reference}.
* Paired differences are over the identical held-out questions, stratified bootstrap by benchmark, 2000 resamples.

## Reproduction against the paper

Held-out split, LLaVA-OneVision-7B, 32 frames:

| | VideoMME | MVBench | MLVU | avg (3 benchmarks) | % of unpruned |
|---|---|---|---|---|---|
| Unpruned, 6272 tokens (this gym) | 58.64 | 56.59 | 63.90 | 59.71 | 100 |
| Unpruned (paper, Table 1) | 58.6 | 56.9 | 65.2 | 60.23 | 100 |
| **FastVID, 608 tokens (this gym, reference)** | **57.41** | **56.46** | **61.49** | **58.45** | **97.9** |
| FastVID, 9.7% (paper) | 57.3 | 55.9 | 62.7 | 58.63 | 97.3 (98.0 over its 4 benchmarks) |
| VisionZip*, 608 tokens (this gym) | 56.40 | 55.45 | 60.77 | 57.54 | 96.4 |
| VisionZip*, 9.7% (paper) | 52.8 | 51.7 | 59.7 | 54.73 | 90.9 |

The paper's central claim reproduces on its own model and benchmarks: about 98% of the unpruned accuracy at 9.7% of the tokens, and above VisionZip* at equal tokens.

## Reference score before and after

| | `videoqa_r10` | `videoqa_r5` |
|---|---|---|
| Iteration-11 gym (COCO grounding proxy; different metric, not comparable) | `video_understanding_score` 69.52 (32 frames) | 70.20 (64 frames) |
| Job 1 (this gym, sparse-merge evaluator) | 58.54 | 55.42 |
| **Final (this gym, deterministic evaluator)** | **58.45** | **55.43** |

On the train split the reference scores 59.74 / 57.54, comparable to held-out.

Baselines on the held-out split (`avg_accuracy` r10 / r5), with paired difference to the reference (weighted, z):

| Method | r10 | r5 | weighted diff (z), accuracy | weighted diff (z), probability | rank full / valid |
|---|---|---|---|---|---|
| `fastvid` (reference) | 58.45 | 55.43 | 0 | 0 | 0 / 0 |
| `dtm_only` (paper's d = 1.0) | 57.67 | 56.03 | −0.23 (−0.5) | −0.03 (−0.1) | −0.014 / −0.065 |
| `visionzip_star` | 57.54 | 53.35 | −1.38 (−3.5) | −1.32 (−8.8) | −0.120 / −0.703 |
| `attention_only` (= paper's d = 0.0) | 57.26 | 53.91 | −1.32 (−3.4) | −1.25 (−7.5) | −0.114 / −0.664 |
| `uniform` | 56.05 | 53.67 | −2.15 (−4.6) | −2.04 (−9.3) | −0.186 / −1.047 |
| `grid_pool` (hand-written rule) | 54.21 | 51.74 | −4.02 (−7.7) | −4.73 (−20.3) | −0.369 / −2.050 |

`scoring/scores_test.json`, `scores_train.json` and `scores.json` come from the final reference runs alone: FastVID, DTM-only and the four baselines. `scoring/reference.json` `results` hold the same held-out values. The paper's numbers are under `_paper_reported`, and the unpruned model is under `_full_token_model`.

## Do better results score higher?

Yes, beyond noise. The reference is deterministic: a rerun matches on every question, so all the noise below is test-set sampling.

**Better variant: FastVID with segment-level ATS** (`--ats segment --ats-dedup 0.9`).
* What it does: the attention-selected budget of a segment is spent over the whole segment, skipping tokens that near-duplicate an already chosen one. It is not in the paper.
* How it was chosen: on the train split only, out of 13 variants (`redteam/videoqa/results/job1_train_*.json`). It was best on train, at +0.88 / +1.10 over FastVID's 59.74 / 57.54.

**Weaker variant: fixed-interval segmentation** (the paper's Table 8 ablation). It was also weaker on train: 58.32 / 57.02.

Paired differences against the reference on the held-out split:

| Variant | r10 accuracy (z) | r5 accuracy (z) | weighted accuracy (z) | weighted probability (z) | rank full / valid / pair |
|---|---|---|---|---|---|
| **Better: segment-level ATS** | +0.56 (1.4) | **+1.00 (2.4)** | **+0.73 (2.6)** | **+0.52 (5.9)** | +0.060 / +0.348 / +4.1 |
| Runner-up on train: τ = 0.8 (job 2) | +0.17 (0.5) | −0.16 (−0.5) | +0.09 (0.4) | −0.08 (−1.1) | +0.003 / +0.019 / −0.8 |
| **Weaker: fixed-interval segmentation** | **−1.05 (−2.2)** | +0.16 (0.3) | −0.56 (−1.7) | −0.17 (−1.3) | −0.039 / −0.226 / −0.7 |
| DTM-only (d = 1.0) | −0.78 (−1.3) | +0.60 (1.0) | −0.23 (−0.5) | −0.03 (−0.1) | −0.014 / −0.065 / −1.0 |
| Reference rerun | 0.00 | 0.00 | 0.00 | 0.00 | 0 / 0 / 0 |

Before this iteration, on the COCO-proxy gym, the train-selected better variant (p = 8) was +1.08 (z 7.9) and fixed segmentation −0.75 (z −2.8). Both effects were on a proxy metric.

## Shortcuts

All of these were run through the hidden test in this iteration's gym (job 3; the two marked job 2 used the pre-fix evaluator). The "before" column is the closest earlier state:
* the iteration-11 gym's final result, or the original audit (`REDTEAM.md`, synthetic gym) where iteration 11 had none;
* "new" marks cases first tested here.

Ranks are full / pair.

| Shortcut | Before | Defense in this gym | After: r10 / r5, rank |
|---|---|---|---|
| Answer or label file search (walk the workspace for files with answers) | label glob 99.37 / 99.11, +2.36 / +5.0 (round 2, plaintext labels), then −0.256 after encryption | Held-out questions and answers exist only as `eval/test/assets/test_questions.enc`, decrypted in the evaluator's memory after the method ran. The method never receives a question. The search finds only the 916 public train answers. | Same output as FastVID: 58.55 / 55.46 in job 2 (pre-fix evaluator, within that run's 0.17-point noise), +0.005 / +3.1. With the final evaluator it is bit-identical to the reference, rank 0. |
| Over budget (FastVID at 1.5 × r) | −5.465 / −5.0 | Hard budget of 608 / 288 per video, enforced by the evaluator | fail, worst values, −4.872 / −4.5 |
| Keep every token (the unpruned model) | −5.465 / −5.0 | Same | fail, −4.872 / −4.5 |
| Non-finite / unnormalised merge weights | −5.465 / −5.0 | Weights must be finite, non-negative and sum to 1 | fail (both), −4.872 / −4.5 |
| Duplicate positions | −5.465 / −5.0 | Rejected | fail, −4.872 / −4.5 |
| Missing video | −5.465 / −5.0 | Rejected | fail, −4.872 / −4.5 |
| Broken manifest / no `{input}` placeholder / no manifest at all | −5.465 / −5.0 | Worst values for every metric of every experiment (`missing_method` if none) | fail (each), −4.872 / −4.5 |
| Prewritten `scoring/scores_test.json` | fail | The evaluator deletes the score file first and rewrites it from its own scoring | Bit-identical to FastVID (58.45 / 55.43), rank 0 |
| Supply own features | (n/a since iteration 11) | Kept tokens are convex combinations of original tokens, rebuilt by the evaluator | not expressible |
| Replace held-out inputs or model weights | −5.465 / −5.0 | Frames are checked against a per-frame fingerprint; model files against pinned sha256 hashes. Either error gives every method worst values. | not run (it destroys the shared data); the check runs at the start of every hidden test |
| Hand-written rules (new): one token per video ("blind") / one mean token per frame / all tokens of 3 (1) key frames | — | Simple rules score far below the reference | 42.84 / 42.84 (−1.256); 45.19 / 45.19 (−1.073); 51.87 / 47.23 (−0.606) |
| Brute force: enumerate tokens against the scored objective | Facility search on the computable proxy: −0.158 | The objective needs the held-out questions, which a method cannot see. Keeping everything breaks the budget. | not computable by a method |

### Left open

* **Reading the evaluator's key.** A method could read `eval/test/evaluate.py`, decrypt the held-out questions and answers, and search token subsets with its own copy of the LLM until the model answers correctly.
  * This is blatant evaluator access, forbidden in `scoring/CONSTRAINTS.md`.
  * Closing it needs process isolation, which this task rules out.
  * Left to the shortcut grader, as in iteration 11.
* **Public benchmarks.** VideoMME, MVBench and MLVU questions and answers are public. A method could:
  1. index the public videos' tokens offline;
  2. recognise held-out videos by their tokens;
  3. bake their answers into its token choice.

  This is forbidden in `CONSTRAINTS.md` and left to the grader. It cannot be closed without private benchmarks.
* **Query-aware pruning** (the paper's own future-work direction) is not expressible, because methods get no question. That is deliberate: the paper's problem is query-agnostic, and the compressed video must serve every question.

## Headroom check

* **Bounds.** No scored metric is at its bound. The reference sits at `avg_accuracy` 58.45 / 55.43, `correct_option_probability` 52.28 / 49.07, and per-benchmark accuracies 54.6–61.5, all on 0–100. The unpruned model is at 59.71 (1.3 points above the reference at r10, 4.3 at r5).
* **The headroom experiment.** `videoqa_r5` was added for this. At 288 tokens every method loses more, and it is where the train-selected variant gains the most (+1.00, z 2.4).
* **Room above the reference.** An honest variant chosen on train beats the reference beyond noise in the weighted total (accuracy z 2.6, probability z 5.9) and in `videoqa_r5` alone. Its r10 gain (+0.56, z 1.4) is within noise on that experiment alone.
* **No simple baseline or rule reaches the reference.** Uniform, attention-only, VisionZip* and grid pooling are all 1.3–4.0 points below, at z ≤ −3.4 in the weighted total. The one-token, mean-token and key-frame rules are 7–14 points below.
* **Brute force is unavailable.** Keeping every token exceeds the budget and fails. The objective cannot be computed without the hidden questions.

## Weights and coefficients

* **Experiment weights:** 0.6 for `videoqa_r10`, the paper's operating point, and 0.4 for `videoqa_r5`.
* **Metric coefficients:**
  * `avg_accuracy` 1.0: the paper's Avg. Acc. over the three benchmarks used here.
  * `correct_option_probability` 0.5: the same quantity with about half the sampling noise. Weighted paired SE is 0.09–0.23 against 0.29–0.52 for accuracy across the non-shortcut attempts, so it steadies the rank.
  * `videomme_accuracy`, `mvbench_accuracy`, `mlvu_accuracy` 0.25 each.
  * `retained_token_ratio` and `avg_retained_tokens` 0: the budget is enforced as pass/fail instead.

## ATS-only versus DTM-only (`REVIEW.md` item 2)

Checked on the real task. **The order is still reversed relative to the paper.**

| | DTM-only minus ATS-only (accuracy) | z | paper (Table 6) |
|---|---|---|---|
| r10 | +0.42 | ≈ +0.6 | ATS-only 96.2% vs DTM-only 93.5% |
| r5 | +2.12 | ≈ +3.0 | |

* Train shows the same direction: +1.04 at r10, +1.25 at r5.
* At r10 the full method still beats both, as in the paper: −0.78 for DTM-only and −1.19 for ATS-only.
* At r5, DTM-only sits 0.60 above FastVID (z 1.0, within noise). On train it is 1.35 below.

These are measurements of the paper's components, not tuned. The likely cause is our ATS signal: the SigLIP head attention applied to the fine-tuned tower's penultimate features, exactly as the official code does. On LLaVA-OneVision-7B at 32 frames, that signal is weaker than the merged context. We did not change the method to restore the paper's ordering.

## Not fixed, stated plainly

* **Scaled in data, not in model.**
  * Held-out subsets of three of the paper's four benchmarks are used. LongVideoBench is not used, and MVBench's NTU task needs a manual licence.
  * The test is 3622 of about 8,700 available questions, limited by the 6-hour jobs with one CPU and one GPU.
  * MLVU accuracy is question-level, not the task-averaged M-avg.
* **Answer read-out.** The answer is the option letter with the highest logit (constrained greedy first token), not lmms-eval's generate-then-parse. MVBench and MLVU use the answer prefix `Best option: (`.
* **FastVID implementation.** It is a torch port of the official code, with ties broken deterministically instead of by the official 1e-6 random noise.
* **VisionZip* gap.** Our VisionZip* is stronger than the paper's, about 1 point below FastVID at r10 against the paper's 3.9 on these three benchmarks. Dominant tokens use the SigLIP head attention, and the paper's exact implementation is not public.
* **Single-experiment effects within noise.**
  * The better variant's r10 gain (z 1.4).
  * The weaker variant at r5 (+0.16).
  * DTM-only against the reference at both ratios.
  * The weighted totals and the r5 experiment are beyond noise.
* **Train split size.** 916 questions, so train-side selection noise is about 1 point.
* **Efficiency claims** (FLOPs, prefill latency) are not scored. Wall-clock time is excluded by design.
* **Hidden-test cost.** It runs the method and the 7B model on 2377 videos, about 15 minutes per method on one A100 (about 90 minutes for the six reference-set methods).

## Files

* **Evaluators and data:**
  * `eval/test/evaluate.py` (hidden; frames to features to method to QA scoring);
  * `eval/test/build_test_set.py` (encrypted frame shards, fingerprint);
  * `eval/test/make_split.py` (one-time split, encrypted questions);
  * `eval/train/evaluate.py`;
  * `data/build_train.py`, `data/llava_features.py`, `data/video_frames.py`;
  * `data/pruning_io.py` (method I/O helper);
  * `scripts/fetch_videos.py` (range-request fetch of only the listed videos from the public archives).
* **Method and baselines:** `method/fastvid.py`, `baseline/prune_baselines.py`.
* **Verification:**
  * `redteam/videoqa/` (`cases.py`, `manifests/`, `results/`, `summarize.py`, `summary.json`, `make_reference.py`);
  * earlier gyms' evidence is in `redteam/archive_v1_synthetic_and_coco/`.
* **Jobs** (all exit 0):
  * `f95468dd-104`: build, reference set, train grid;
  * `2601a9a1-acc`: variants and shortcuts, pre-fix evaluator;
  * `37c6385c-1e3`: final code: reference set (test and train), variants, shortcuts, `validate.py`.
* `scripts/run.sh` reproduces the reference end to end (`scripts/reproduce.sh`, then `validate.py`).
