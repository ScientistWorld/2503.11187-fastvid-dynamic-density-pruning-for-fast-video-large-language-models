"""Baseline video-token pruning methods (same input/output contract as method/fastvid.py).

Every frame keeps k = floor(196 * r) tokens (the experiment's budget):

* ``uniform``         content-agnostic: k evenly spaced tokens of every frame.
* ``attention_only``  the k tokens of every frame with the highest head attention
                      (single-principle saliency pruning, LLaVA-PruMerge-style).
* ``visionzip_star``  VisionZip applied after pooling, per frame (the paper's VisionZip*):
                      dominant tokens by head attention and contextual tokens in a
                      54:10 ratio; contextual tokens are evenly spaced targets among the
                      remaining tokens, every remaining token is merged into its most
                      similar target, merged tokens are plain averages.
* ``grid_pool``       hand-written rule: average-pool every frame's 14 x 14 grid into
                      g x g cells (g = floor(sqrt(k))), each cell placed at its centre token.

    python baseline/prune_baselines.py --input DIR --output OUT.npz --method visionzip_star
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.pruning_io import OutputWriter, load_inputs  # noqa: E402

GRID = 14


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def frame_tokens(method: str, feats: np.ndarray, sal: np.ndarray, k: int) -> tuple[list[int], list]:
    n = sal.shape[0]
    if method == "uniform":
        idx = np.unique(np.linspace(0, n - 1, k).round().astype(np.int64))
        return idx.tolist(), [None] * len(idx)
    if method == "attention_only":
        idx = np.argsort(-sal, kind="stable")[:k]
        return idx.tolist(), [None] * len(idx)
    if method == "visionzip_star":
        n_dom = min(k, int(round(k * 54 / 64)))
        n_ctx = k - n_dom
        order = np.argsort(-sal, kind="stable")
        pos, src = order[:n_dom].tolist(), [None] * n_dom
        if n_ctx > 0:
            rest = np.sort(order[n_dom:])
            step = max(1, len(rest) // n_ctx)
            targets = rest[::step][:n_ctx]
            others = np.setdiff1d(rest, targets)
            f = feats.astype(np.float32)
            assign = np.argmax(_normalize(f[others]) @ _normalize(f[targets]).T, axis=1)
            for a, t in enumerate(targets):
                members = [int(t)] + [int(o) for o in others[assign == a]]
                pos.append(int(t))
                src.append((members, [1.0 / len(members)] * len(members)))
        return pos, src
    if method == "grid_pool":
        g = max(1, int(math.isqrt(k)))
        edges = np.linspace(0, GRID, g + 1).round().astype(int)
        pos, src = [], []
        for i in range(g):
            for j in range(g):
                rows = np.arange(edges[i], edges[i + 1])
                cols = np.arange(edges[j], edges[j + 1])
                cell = (rows[:, None] * GRID + cols[None, :]).reshape(-1)
                centre = int(rows[len(rows) // 2] * GRID + cols[len(cols) // 2])
                pos.append(centre)
                src.append((cell.tolist(), [1.0 / len(cell)] * len(cell)))
        return pos, src
    raise ValueError(f"unknown baseline {method}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--method", choices=["uniform", "attention_only", "visionzip_star", "grid_pool"], required=True)
    args = ap.parse_args()
    task, arr = load_inputs(args.input)
    n_tok = int(task["tokens_per_frame"])
    k = int(n_tok * float(task["retention_ratio"]))
    writer = OutputWriter()
    for v in range(arr["token_features"].shape[0]):
        positions, sources = [], []
        for f in range(arr["token_features"].shape[1]):
            pos, src = frame_tokens(args.method, arr["token_features"][v, f], arr["salience"][v, f], k)
            base = f * n_tok
            positions += [base + p for p in pos]
            sources += [None if s is None else ([base + i for i in s[0]], s[1]) for s in src]
        writer.add(int(arr["video_ids"][v]), positions, sources)
    writer.save(args.output)


if __name__ == "__main__":
    main()
