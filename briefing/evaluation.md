# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

The paper reports video QA accuracy on MVBench, LongVideoBench, MLVU, and VideoMME, plus average accuracy. It also reports retained token ratio, theoretical TFLOPs for video tokens, prefill latency, and speedup.

This reusable gym evaluates the same core pruning objective on controlled video-token artifacts. Benefit metrics are semantic retention score, salient-token recall, context-label coverage, transition-boundary recall, and weighted reconstruction cosine. Constraint metrics are retained-token ratio, pruned-token ratio, average retained tokens, and a relative FLOPs proxy based on retained token ratio.

## Baselines and Targets

The main paper target is the LLaVA-OneVision 7B setting at about 10% retention: the proposed compression system retains 98.0% of vanilla average accuracy while keeping 9.7% of video tokens and 8.3% of video-token TFLOPs. Baselines include uniform per-frame token retention and attention-only token selection.

## Evaluation Protocol

Run a method to produce JSON artifacts in `outputs/` with retained token indices, merged features, and metadata. Then run `scripts/evaluate.sh`, which reads only `eval/` code and `data/` artifacts and writes `scoring/scores.json`. Methods must use the same benchmark artifact and retention-ratio setting for fair comparison.
