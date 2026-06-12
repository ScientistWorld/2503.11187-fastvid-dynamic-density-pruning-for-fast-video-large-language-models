"""Baseline token-pruning methods with the same output contract as FastVID."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def run(input_path: Path, output_path: Path, method: str, retention_ratio: float, name: str | None = None) -> None:
    data = np.load(input_path, allow_pickle=True)
    token_features = data["token_features"]
    salience = data["salience"]
    videos = []
    for video_i in range(token_features.shape[0]):
        frames, tokens, _ = token_features[video_i].shape
        per_frame = max(1, int(tokens * retention_ratio))
        retained = []
        features = []
        for frame_i in range(frames):
            if method == "uniform":
                idx = np.linspace(0, tokens - 1, per_frame, dtype=np.int64)
            elif method == "attention_only":
                idx = np.argsort(-salience[video_i, frame_i])[:per_frame]
            else:
                raise ValueError(f"unknown baseline: {method}")
            for token_i in idx:
                retained.append([frame_i, int(token_i)])
                features.append(token_features[video_i, frame_i, token_i])
        videos.append(
            {
                "video_id": int(video_i),
                "retained_indices": retained,
                "retained_features": np.stack(features).astype(np.float32).tolist(),
                "roles": [method] * len(retained),
                "retained_tokens": len(retained),
                "original_tokens": frames * tokens,
            }
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps({"method": name or method, "config": {"retention_ratio": retention_ratio}, "videos": videos})
    )
    print(output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/fastvid_token_benchmark.npz"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=["uniform", "attention_only"], required=True)
    parser.add_argument("--retention-ratio", type=float, default=0.10)
    parser.add_argument("--name", type=str, default=None)
    args = parser.parse_args()
    run(args.input, args.output, args.method, args.retention_ratio, args.name)


if __name__ == "__main__":
    main()
