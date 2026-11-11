# Evaluation

## What is measured

The paper measures the downstream video question-answering accuracy of a 7B video LLM fed the compressed tokens. This gym replaces the downstream model by direct measurements of the information the compressed tokens still carry, computed from object-instance masks (COCO polygons projected into every frame) that methods never see. A token "sits on" an object if the object covers at least 25% of its 16 x 16 pixel cell. A retained token *represents* an object at a frame if it sits on that object at that frame and at least half of its merge weight comes from tokens of the same object.

Benefit metrics (per experiment, averaged over all (object, shot) pairs of all videos):

- `frame_object_recall` - for every object and shot, the fraction of the shot's frames in which the object is visible and represented by a retained token; in percent. Temporal detail.
- `shot_object_recall` - percentage of (object, shot) pairs represented in at least one frame of the shot. Segment context.
- `object_feature_fidelity` - for every (object, shot) pair, the best cosine similarity (clipped at 0) between the object's mean original token feature in the shot and a retained (merged) token of the same shot. Appearance retained.
- `video_understanding_score` - `(frame_object_recall + shot_object_recall + 100 * object_feature_fidelity) / 3`, on 0-100 (the unpruned input scores 100). Primary metric.

Reported, not ranked:

- `context_reconstruction` - mean over all original tokens of the best cosine similarity to a retained token of the same shot. It needs no labels, so a method can compute and optimise it directly; it is shown for diagnosis only.
- `retained_token_ratio`, `avg_retained_tokens` - the budget actually used.

## Constraint

The token budget is a hard constraint fixed by the evaluator: at most `frames * floor(196 * 0.10)` tokens per video (608 for 32 frames, 1216 for 64 frames, i.e. 9.7% of the video tokens). A video over budget, a missing video, duplicate or out-of-range positions, or merge weights that are not finite, non-negative and summing to 1 fail the run; a failed run receives the worst value of every metric of that experiment (score 0, ratio 100%).

## Protocol

A method is registered as a manifest `outputs/<name>.json`:

```json
{"method": "my_method", "command": "python my_code.py --input {input} --output {output}"}
```

The evaluator runs the command on an input `.npz` file and reads the output JSON
`{"videos": [{"video_id": int, "positions": [...], "sources": [...]}, ...]}`, where `sources[i]` is `null` for an unmodified token or `[[source indices], [weights]]` for a merged one. It rebuilds every retained feature itself from the original tokens and the weights and recomputes every metric; nothing else the method writes is read. `{experiment}` may also be used in the command.

- `bash scripts/evaluate_train.sh` (and `scripts/evaluate.sh`) runs every manifest on the public train split (`data/downloads/<experiment>_train_inputs.npz`, labels in `*_train_labels.npz`) and writes `scoring/scores_train.json` (`scoring/scores.json`). Use it for development and hyperparameter selection.
- `bash scripts/evaluate_test.sh` runs every manifest on the held-out split, which only the hidden evaluator can read: held-out videos come in shards of 24, and the command is run once per shard, so a method must handle any number of videos per input file. Results go to `scoring/scores_test.json`.

The train and held-out splits are built the same way from disjoint sets of photographs (32 + 16 train videos, 96 + 96 held-out videos).

## Baselines

- `uniform` - 19 evenly spaced tokens in every frame.
- `attention_only` - the 19 tokens with the highest head attention in every frame.
- `visionzip_star` - per frame, 16 highest-attention tokens plus 3 evenly spaced targets into which all other tokens of the frame are merged (the paper's VisionZip* comparison).

`scoring/reference.json` holds the reference method's held-out results (the target to beat) and the baselines'; the paper's own video-QA numbers are kept there under `_paper_reported` for context only.
