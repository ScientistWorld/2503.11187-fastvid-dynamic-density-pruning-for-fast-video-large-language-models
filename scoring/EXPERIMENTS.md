# Experiment Overview

Both experiments ask the paper's question directly: after compressing a video's tokens before the language model, does a frozen video LLM (LLaVA-OneVision-7B) still answer questions about the video correctly? Accuracy is measured on held-out multiple-choice questions from VideoMME, MVBench and MLVU that the compression never sees, so a method is rewarded for keeping what questions about the video need, not for agreeing with any particular compression procedure. Every method is compared at the same, evaluator-fixed token budget. Each experiment is reported for the reference method, four simple compressions (content-agnostic, attention-only, attention plus uniform merging, spatial pooling) and a component ablation of the reference; the unpruned model is reported for orientation.

## videoqa_r10 (weight 0.6)
32 frames x 196 tokens, at most 608 of the 6272 video tokens per video (9.7%), the paper's headline operating point on this model. Establishes how much of the unpruned model's question-answering accuracy survives a 10x token reduction, per benchmark (short clips, hour-long videos, multi-task long videos) and on average, and whether the reference keeps more of it than simple compressions at the same budget.

## videoqa_r5 (weight 0.4)
The same videos and questions at half the budget: at most 288 tokens per video (4.6%), beyond the paper's lowest ratio. At 9 tokens per frame the accuracy loss of every method is larger, so this experiment measures how gracefully compression degrades under extreme budgets and leaves the most room for methods that spend a scarce budget better across frames, segments and content.
