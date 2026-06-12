"""Deterministic token benchmark for FastVID-style video token pruning.

The real paper evaluates on large video-question answering benchmarks with
Video LLMs. This module provides a small, method-agnostic token artifact that
preserves the same evaluation problem: retain a small subset of spatiotemporal
video tokens while preserving temporal changes, salient detail tokens, and
segment-level visual context.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


DEFAULT_PATH = Path("data/fastvid_token_benchmark.npz")


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), eps)


def _make_video(rng: np.random.Generator, video_id: int, frames: int, tokens: int, dim: int) -> dict[str, np.ndarray]:
    segments = int(rng.integers(4, 9))
    raw_lengths = rng.multinomial(frames - segments, np.ones(segments) / segments) + 1
    boundaries = np.cumsum(raw_lengths)[:-1].astype(np.int64)

    frame_features = np.zeros((frames, dim), dtype=np.float32)
    token_features = np.zeros((frames, tokens, dim), dtype=np.float32)
    salience = np.zeros((frames, tokens), dtype=np.float32)
    important = np.zeros((frames, tokens), dtype=bool)
    context_labels = np.zeros((frames, tokens), dtype=np.int64)

    base_contexts = 10
    context_proto = l2_normalize(rng.normal(size=(base_contexts, dim)).astype(np.float32))
    salient_proto = l2_normalize(rng.normal(size=(dim,)).astype(np.float32))

    start = 0
    for seg_idx, end in enumerate(list(boundaries) + [frames]):
        length = end - start
        scene_proto = l2_normalize(rng.normal(size=(dim,)).astype(np.float32))
        seg_contexts = rng.choice(base_contexts, size=4, replace=False)
        salient_positions = rng.choice(tokens, size=max(2, tokens // 16), replace=False)
        rare_positions = rng.choice(tokens, size=max(1, tokens // 24), replace=False)

        for local_i, frame_i in enumerate(range(start, end)):
            drift = (local_i / max(length - 1, 1)) * 0.12
            frame_features[frame_i] = l2_normalize(
                scene_proto + drift * rng.normal(size=(dim,)).astype(np.float32)
            )
            for token_i in range(tokens):
                ctx = int(seg_contexts[(token_i + frame_i + video_id) % len(seg_contexts)])
                context_labels[frame_i, token_i] = ctx + seg_idx * base_contexts
                token_features[frame_i, token_i] = (
                    0.58 * context_proto[ctx]
                    + 0.30 * scene_proto
                    + 0.12 * rng.normal(size=(dim,)).astype(np.float32)
                )
                salience[frame_i, token_i] = 0.05 + 0.10 * rng.random()

            # Salient details are sparse and can move across nearby frames.
            shifted = (salient_positions + local_i) % tokens
            token_features[frame_i, shifted] = (
                0.68 * salient_proto
                + 0.20 * scene_proto
                + 0.12 * rng.normal(size=(len(shifted), dim)).astype(np.float32)
            )
            salience[frame_i, shifted] = 0.82 + 0.18 * rng.random(len(shifted))
            important[frame_i, shifted] = True

            token_features[frame_i, rare_positions] = (
                0.45 * l2_normalize(rng.normal(size=(len(rare_positions), dim)).astype(np.float32))
                + 0.35 * scene_proto
                + 0.20 * rng.normal(size=(len(rare_positions), dim)).astype(np.float32)
            )
            salience[frame_i, rare_positions] = np.maximum(salience[frame_i, rare_positions], 0.40)
            important[frame_i, rare_positions] = True
        start = end

    return {
        "token_features": l2_normalize(token_features).astype(np.float32),
        "frame_features": l2_normalize(frame_features).astype(np.float32),
        "salience": salience.astype(np.float32),
        "important": important,
        "context_labels": context_labels,
        "boundaries": boundaries,
    }


def generate_dataset(path: Path = DEFAULT_PATH, videos: int = 24, frames: int = 32, tokens: int = 64, dim: int = 48, seed: int = 250311187) -> Path:
    rng = np.random.default_rng(seed)
    samples = [_make_video(rng, i, frames, tokens, dim) for i in range(videos)]
    np.savez_compressed(
        path,
        token_features=np.stack([s["token_features"] for s in samples]),
        frame_features=np.stack([s["frame_features"] for s in samples]),
        salience=np.stack([s["salience"] for s in samples]),
        important=np.stack([s["important"] for s in samples]),
        context_labels=np.stack([s["context_labels"] for s in samples]),
        boundaries=np.array([s["boundaries"] for s in samples], dtype=object),
        seed=np.array(seed),
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--videos", type=int, default=24)
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--dim", type=int, default=48)
    parser.add_argument("--seed", type=int, default=250311187)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    path = generate_dataset(args.output, args.videos, args.frames, args.tokens, args.dim, args.seed)
    print(path)


if __name__ == "__main__":
    main()
