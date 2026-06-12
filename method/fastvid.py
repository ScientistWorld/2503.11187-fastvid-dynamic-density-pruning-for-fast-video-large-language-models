"""FastVID dynamic density pruning on video-token artifacts.

This is a compact implementation of the paper's actual computational steps:
DySeg, attention-based token selection, density-peak anchor selection, cosine
assignment, and anchor-centric aggregation while preserving anchor positions.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class FastVIDConfig:
    retention_ratio: float = 0.10
    c: int = 8
    tau: float = 0.90
    d: float = 0.40
    p: int = 4
    beta: float = 0.60
    knn_k: int = 4
    seed: int = 0


def _normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), eps)


def dyseg(frame_features: np.ndarray, c: int, tau: float) -> list[tuple[int, int]]:
    features = _normalize(frame_features.astype(np.float32))
    transitions = np.sum(features[:-1] * features[1:], axis=1)
    cut = set()
    if c > 1 and transitions.size:
        for idx in np.argsort(transitions)[: min(c - 1, transitions.size)]:
            cut.add(int(idx))
    for idx in np.nonzero(transitions < tau)[0]:
        cut.add(int(idx))
    starts = [0]
    ends = []
    for idx in sorted(cut):
        ends.append(idx + 1)
        starts.append(idx + 1)
    ends.append(frame_features.shape[0])
    return [(s, e) for s, e in zip(starts, ends) if e > s]


def density_peak_scores(tokens: np.ndarray, k: int = 4) -> np.ndarray:
    if len(tokens) == 0:
        return np.empty((0,), dtype=np.float32)
    normed = tokens.astype(np.float32)
    diff = normed[:, None, :] - normed[None, :, :]
    dist = np.linalg.norm(diff, axis=-1) / np.sqrt(tokens.shape[-1])
    k_eff = min(max(1, k), len(tokens))
    nearest = np.partition(dist, kth=k_eff - 1, axis=1)[:, :k_eff]
    rho = np.exp(-np.mean(nearest**2, axis=1))
    delta = np.zeros_like(rho)
    for i in range(len(tokens)):
        higher = np.nonzero(rho > rho[i])[0]
        delta[i] = np.min(dist[i, higher]) if higher.size else np.max(dist[i])
    return rho * delta


def _allocate_counts(total: int, slots: int) -> list[int]:
    if slots <= 0:
        return []
    base, rem = divmod(int(total), int(slots))
    return [base + (1 if i < rem else 0) for i in range(slots)]


def _merge_to_anchors(anchor_tokens: np.ndarray, merge_tokens: np.ndarray, beta: float) -> np.ndarray:
    if len(anchor_tokens) == 0:
        return anchor_tokens
    if len(merge_tokens) == 0:
        return anchor_tokens.copy()
    sim = _normalize(merge_tokens) @ _normalize(anchor_tokens).T
    assignment = np.argmax(sim, axis=1)
    merged = anchor_tokens.copy()
    for anchor_i in range(len(anchor_tokens)):
        members = merge_tokens[assignment == anchor_i]
        if len(members):
            merged[anchor_i] = beta * anchor_tokens[anchor_i] + (1.0 - beta) * members.mean(axis=0)
    return merged


def prune_video(token_features: np.ndarray, frame_features: np.ndarray, salience: np.ndarray, cfg: FastVIDConfig) -> dict:
    frames, tokens_per_frame, dim = token_features.shape
    segments = dyseg(frame_features, cfg.c, cfg.tau)
    retain_per_frame = max(1, int(tokens_per_frame * cfg.retention_ratio))
    salient_per_frame = max(0, retain_per_frame - int(retain_per_frame * cfg.d))
    context_per_frame = retain_per_frame - salient_per_frame

    retained_indices: list[list[int]] = []
    retained_features: list[np.ndarray] = []
    token_roles: list[str] = []
    metadata_segments = []

    # ATS: per-frame top attention/salience tokens.
    salient_by_frame = []
    for frame_i in range(frames):
        count = min(salient_per_frame, tokens_per_frame)
        idx = np.argsort(-salience[frame_i])[:count] if count else np.array([], dtype=np.int64)
        salient_by_frame.append(set(map(int, idx)))
        for token_i in idx:
            retained_indices.append([frame_i, int(token_i)])
            retained_features.append(token_features[frame_i, token_i])
            token_roles.append("ats")

    for seg_start, seg_end in segments:
        length = seg_end - seg_start
        anchor_offsets = list(range(length - 1, -1, -cfg.p))
        anchor_frames = [seg_start + off for off in reversed(anchor_offsets)]
        total_context = context_per_frame * length
        counts = _allocate_counts(total_context, len(anchor_frames))
        metadata_segments.append({"start": seg_start, "end": seg_end, "anchor_frames": anchor_frames})

        for frame_i, anchor_count in zip(anchor_frames, counts):
            if anchor_count <= 0:
                continue
            candidates = [i for i in range(tokens_per_frame) if i not in salient_by_frame[frame_i]]
            if not candidates:
                continue
            candidate_tokens = token_features[frame_i, candidates]
            scores = density_peak_scores(candidate_tokens, cfg.knn_k)
            chosen_local = np.argsort(-scores)[: min(anchor_count, len(candidates))]
            chosen_tokens = [candidates[int(i)] for i in chosen_local]
            anchor_features = token_features[frame_i, chosen_tokens]
            merge_features = []
            chosen_set = set(map(int, chosen_tokens))
            for merge_frame_i in range(seg_start, seg_end):
                for token_i in range(tokens_per_frame):
                    if token_i in salient_by_frame[merge_frame_i]:
                        continue
                    if merge_frame_i == frame_i and token_i in chosen_set:
                        continue
                    merge_features.append(token_features[merge_frame_i, token_i])
            merge_arr = np.stack(merge_features).astype(np.float32) if merge_features else np.empty((0, dim), dtype=np.float32)
            merged = _merge_to_anchors(anchor_features, merge_arr, cfg.beta)
            for token_i, feature in zip(chosen_tokens, merged):
                retained_indices.append([frame_i, int(token_i)])
                retained_features.append(feature.astype(np.float32))
                token_roles.append("dtm")

    order = np.lexsort((np.array([i[1] for i in retained_indices]), np.array([i[0] for i in retained_indices])))
    retained_indices_arr = np.array(retained_indices, dtype=np.int64)[order]
    retained_features_arr = np.stack(retained_features).astype(np.float32)[order]
    token_roles_arr = np.array(token_roles, dtype=object)[order]
    unique_key = retained_indices_arr[:, 0] * tokens_per_frame + retained_indices_arr[:, 1]
    _, unique_pos = np.unique(unique_key, return_index=True)
    unique_pos = np.sort(unique_pos)
    retained_indices_arr = retained_indices_arr[unique_pos]
    retained_features_arr = retained_features_arr[unique_pos]
    token_roles_arr = token_roles_arr[unique_pos]

    return {
        "retained_indices": retained_indices_arr.tolist(),
        "retained_features": retained_features_arr.tolist(),
        "roles": token_roles_arr.tolist(),
        "segments": metadata_segments,
        "retained_tokens": int(len(retained_indices_arr)),
        "original_tokens": int(frames * tokens_per_frame),
    }


def run(input_path: Path, output_path: Path, cfg: FastVIDConfig, name: str = "fastvid") -> None:
    data = np.load(input_path, allow_pickle=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results = {
        "method": name,
        "config": cfg.__dict__,
        "videos": [],
    }
    for video_i in range(data["token_features"].shape[0]):
        result = prune_video(
            data["token_features"][video_i],
            data["frame_features"][video_i],
            data["salience"][video_i],
            cfg,
        )
        result["video_id"] = int(video_i)
        results["videos"].append(result)
    output_path.write_text(json.dumps(results))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/fastvid_token_benchmark.npz"))
    parser.add_argument("--output", type=Path, default=Path("outputs/fastvid.json"))
    parser.add_argument("--retention-ratio", type=float, default=0.10)
    parser.add_argument("--c", type=int, default=8)
    parser.add_argument("--tau", type=float, default=0.90)
    parser.add_argument("--d", type=float, default=0.40)
    parser.add_argument("--p", type=int, default=4)
    parser.add_argument("--beta", type=float, default=0.60)
    parser.add_argument("--knn-k", type=int, default=4)
    parser.add_argument("--name", type=str, default="fastvid")
    args = parser.parse_args()
    cfg = FastVIDConfig(args.retention_ratio, args.c, args.tau, args.d, args.p, args.beta, args.knn_k)
    run(args.input, args.output, cfg, args.name)
    print(args.output)


if __name__ == "__main__":
    main()
