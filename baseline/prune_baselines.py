"""Baseline video-token pruning methods (same input/output contract as FastVID).

* ``uniform``         content-agnostic: every frame keeps r*N evenly spaced tokens.
* ``attention_only``  every frame keeps its r*N tokens with the highest
                      [CLS]-style head attention (single-principle detail pruning).
* ``visionzip_star``  VisionZip applied after pooling, per frame (the paper's
                      VisionZip* baseline): dominant tokens by head attention and
                      contextual tokens in a 54:10 ratio; contextual tokens are
                      uniformly sampled targets into which every remaining token
                      is merged (by cosine similarity, plain averaging).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def prune_video(method: str, tokens: np.ndarray, salience: np.ndarray, ratio: float) -> tuple[list[int], list]:
    frames, n_tok, _ = tokens.shape
    per_frame = max(1, int(n_tok * ratio))
    positions: list[int] = []
    sources: list = []
    for f in range(frames):
        base = f * n_tok
        if method == "uniform":
            idx = np.unique(np.linspace(0, n_tok - 1, per_frame).round().astype(np.int64))
            positions += [base + int(t) for t in idx]
            sources += [None] * len(idx)
        elif method == "attention_only":
            idx = np.argsort(-salience[f], kind="stable")[:per_frame]
            positions += [base + int(t) for t in idx]
            sources += [None] * len(idx)
        elif method == "visionzip_star":
            n_dom = min(per_frame, int(round(per_frame * 54 / 64)))
            n_ctx = per_frame - n_dom
            order = np.argsort(-salience[f], kind="stable")
            dom = order[:n_dom]
            positions += [base + int(t) for t in dom]
            sources += [None] * len(dom)
            if n_ctx > 0:
                rest = np.sort(order[n_dom:])
                step = max(1, len(rest) // n_ctx)
                targets = rest[::step][:n_ctx]
                others = np.setdiff1d(rest, targets)
                feats = tokens[f].astype(np.float32)
                assign = np.argmax(_normalize(feats[others]) @ _normalize(feats[targets]).T, axis=1)
                for a, t in enumerate(targets):
                    members = [int(t)] + [int(o) for o in others[assign == a]]
                    positions.append(base + int(t))
                    sources.append([[base + m for m in members], [1.0 / len(members)] * len(members)])
        else:
            raise ValueError(f"unknown baseline {method}")
    return positions, sources


def run(input_path: Path, output_path: Path, method: str, name: str, ratio_override: float | None) -> None:
    with np.load(input_path, allow_pickle=False) as z:
        tokens = z["token_features"]
        salience = z["salience"]
        video_ids = z["video_ids"]
        ratio = float(ratio_override if ratio_override is not None else z["retention_ratio"])
    videos = []
    for v in range(tokens.shape[0]):
        pos, src = prune_video(method, tokens[v], salience[v], ratio)
        videos.append({"video_id": int(video_ids[v]), "positions": pos, "sources": src})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({"method": name, "retention_ratio": ratio, "videos": videos}))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=["uniform", "attention_only", "visionzip_star"], required=True)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--retention-ratio", type=float, default=None)
    args = parser.parse_args()
    run(args.input, args.output, args.method, args.name or args.method, args.retention_ratio)


if __name__ == "__main__":
    main()
