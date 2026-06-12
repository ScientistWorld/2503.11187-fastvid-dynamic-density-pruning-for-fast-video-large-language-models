"""Held-out test-slice evaluator for the controlled token-pruning gym.

This file intentionally duplicates the train-slice scoring logic so the hidden
test evaluator is independent from eval/train/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


TEST_VIDEO_IDS = (1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23)
EXPERIMENT = "controlled_token_pruning"


def _normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), eps)


def _method_name(path: Path, obj: dict, used: set[str]) -> str:
    name = str(obj.get("method") or path.stem)
    if name in used:
        name = path.stem
    return name


def _load_outputs(paths: list[Path]) -> dict[str, dict]:
    loaded = {}
    for path in paths:
        obj = json.loads(path.read_text())
        name = _method_name(path, obj, set(loaded))
        loaded[name] = obj
    return loaded


def _train_method_names(path: Path) -> list[str]:
    obj = json.loads(path.read_text())
    experiments = obj.get("experiments", obj)
    exp = experiments.get(EXPERIMENT)
    if not isinstance(exp, dict):
        raise ValueError(f"{path} does not contain experiment '{EXPERIMENT}'")
    results = exp.get("results", exp)
    if not isinstance(results, dict):
        raise ValueError(f"{path} does not contain method results for '{EXPERIMENT}'")
    return [name for name in results if not name.startswith("_")]


def _videos_by_id(outputs: dict) -> dict[int, dict]:
    videos = outputs.get("videos")
    if not isinstance(videos, list):
        raise ValueError("output JSON must contain a 'videos' list")

    indexed = {}
    for video in videos:
        vid = int(video["video_id"])
        if vid in indexed:
            raise ValueError(f"duplicate video_id {vid}")
        indexed[vid] = video
    return indexed


def _score_method(data: np.lib.npyio.NpzFile, outputs: dict, video_ids: tuple[int, ...]) -> dict[str, float]:
    token_features = data["token_features"]
    important = data["important"]
    context_labels = data["context_labels"]
    boundaries = data["boundaries"]
    salience = data["salience"]

    videos = _videos_by_id(outputs)
    missing = [vid for vid in video_ids if vid not in videos]
    if missing:
        raise ValueError(f"output JSON is missing required test video_ids: {missing}")

    retention = []
    salient_recalls = []
    context_coverages = []
    boundary_recalls = []
    reconstruction = []
    actual_retained_tokens = []

    for vid in video_ids:
        video = videos[vid]
        retained = np.array(video["retained_indices"], dtype=np.int64)
        retained_features = np.array(video["retained_features"], dtype=np.float32)

        if retained.ndim != 2 or retained.shape[1] != 2:
            raise ValueError(f"video_id {vid}: retained_indices must have shape [N, 2]")
        if retained_features.ndim != 2 or retained_features.shape[0] != retained.shape[0]:
            raise ValueError(f"video_id {vid}: retained_features must align with retained_indices")

        frames, tokens, dim = token_features[vid].shape
        if retained_features.shape[1] != dim:
            raise ValueError(f"video_id {vid}: retained_features have wrong feature dimension")
        if np.any(retained[:, 0] < 0) or np.any(retained[:, 0] >= frames):
            raise ValueError(f"video_id {vid}: retained frame index out of range")
        if np.any(retained[:, 1] < 0) or np.any(retained[:, 1] >= tokens):
            raise ValueError(f"video_id {vid}: retained token index out of range")

        flat_total = frames * tokens
        flat_retained = retained[:, 0] * tokens + retained[:, 1]
        ret_set = set(map(int, flat_retained))
        if len(ret_set) != len(flat_retained):
            raise ValueError(f"video_id {vid}: retained_indices must not contain duplicates")
        actual_retained_tokens.append(float(len(ret_set)))

        important_flat = important[vid].reshape(-1)
        important_indices = np.nonzero(important_flat)[0]
        salient_recalls.append(float(np.mean([idx in ret_set for idx in important_indices])) if len(important_indices) else 1.0)

        labels = context_labels[vid].reshape(-1)
        context_mask = ~important_flat
        needed_labels = set(map(int, labels[context_mask]))
        kept_context = [idx for idx in ret_set if context_mask[idx]]
        kept_labels = set(map(int, labels[kept_context])) if kept_context else set()
        context_coverages.append(len(kept_labels & needed_labels) / max(1, len(needed_labels)))

        boundary_hits = []
        for boundary in boundaries[vid]:
            before = [(int(boundary) - 1) * tokens + j for j in range(tokens)]
            after = [int(boundary) * tokens + j for j in range(tokens)]
            boundary_hits.append(any(i in ret_set for i in before) and any(i in ret_set for i in after))
        boundary_recalls.append(float(np.mean(boundary_hits)) if boundary_hits else 1.0)

        if len(ret_set) == 0:
            reconstruction.append(0.0)
        else:
            original_flat = token_features[vid].reshape(-1, dim)
            sims = _normalize(original_flat) @ _normalize(retained_features).T
            weights = 0.25 + salience[vid].reshape(-1)
            reconstruction.append(float(np.average(np.max(sims, axis=1), weights=weights)))
        retention.append(len(ret_set) / flat_total)

    salient = float(np.mean(salient_recalls))
    context = float(np.mean(context_coverages))
    boundary = float(np.mean(boundary_recalls))
    recon = float(np.mean(reconstruction))
    retained_ratio = float(np.mean(retention))
    semantic_retention = 100.0 * (0.25 * salient + 0.35 * context + 0.20 * boundary + 0.20 * recon)
    semantic_balance = 100.0 * min(salient, context, boundary, recon)

    return {
        "semantic_retention_score": semantic_retention,
        "semantic_balance_score": semantic_balance,
        "salient_token_recall": 100.0 * salient,
        "context_label_coverage": 100.0 * context,
        "transition_boundary_recall": 100.0 * boundary,
        "weighted_reconstruction_cosine": recon,
        "retained_token_ratio": 100.0 * retained_ratio,
        "pruned_token_ratio": 100.0 * (1.0 - retained_ratio),
        "relative_flops_proxy": 100.0 * retained_ratio * retained_ratio,
        "avg_retained_tokens": float(np.mean(actual_retained_tokens)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/fastvid_token_benchmark.npz"))
    parser.add_argument("--outputs", type=Path, nargs="+", required=True)
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores_test.json"))
    parser.add_argument("--methods-from", type=Path, default=Path("scoring/scores_train.json"))
    args = parser.parse_args()

    data = np.load(args.data, allow_pickle=True)
    loaded = _load_outputs(args.outputs)
    if args.methods_from.exists():
        train_names = _train_method_names(args.methods_from)
        missing = [name for name in train_names if name not in loaded]
        if missing:
            raise ValueError(f"missing output JSON for train-scored methods: {missing}")
        loaded = {name: loaded[name] for name in train_names}

    experiment = {"results": {}}
    for name, output in loaded.items():
        experiment["results"][name] = _score_method(data, output, TEST_VIDEO_IDS)

    scores = {
        "_metadata": {
            "slice": "test",
            "split": "odd_video_ids",
            "video_ids": list(TEST_VIDEO_IDS),
            "matched_methods_from": str(args.methods_from) if args.methods_from.exists() else None,
        },
        "experiments": {EXPERIMENT: experiment},
    }
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(scores, indent=2) + "\n")
    print(args.scores)


if __name__ == "__main__":
    main()
