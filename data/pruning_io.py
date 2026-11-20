"""Reading method inputs and writing method outputs for the video-token pruning task.

Input directory (``{input}`` in a method manifest):

    features.npz   token_features (V, 32, 196, 3584) float16  LLM-input video tokens, raster order per frame
                   frame_features (V, 32, 1152)       float32  global feature of every frame
                   salience       (V, 32, 196)        float32  per-token attention of a frozen pooling head
                   video_ids      (V,)                int64
    task.json      {"experiment", "retention_ratio", "budget_per_video", "frames", "tokens_per_frame", "grid"}

Output file (``{output}``, an ``.npz``), one compressed-sparse-row block for all videos:

    video_ids   (V,)        the input video ids
    keep_ptr    (V+1,)      positions[keep_ptr[i]:keep_ptr[i+1]] are the tokens kept for video i
    positions   (K,)        flat token index f * 196 + t in [0, 6272) where each kept token is placed
    src_ptr     (K+1,)      src_index/src_weight[src_ptr[j]:src_ptr[j+1]] build kept token j
    src_index   (S,)        flat indices of the original tokens merged into a kept token
    src_weight  (S,)        convex weights (non-negative, summing to 1 per kept token)

A plain pruned token is one source (itself) with weight 1.  At most
``budget_per_video`` tokens may be kept per video.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_inputs(input_dir: str | Path) -> tuple[dict, dict]:
    input_dir = Path(input_dir)
    task = json.loads((input_dir / "task.json").read_text())
    with np.load(input_dir / "features.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in ("token_features", "frame_features", "salience", "video_ids")}
    return task, arrays


class OutputWriter:
    """Collects kept tokens video by video and writes the output ``.npz``."""

    def __init__(self) -> None:
        self.video_ids: list[int] = []
        self.n_keep: list[int] = [0]
        self.positions: list[np.ndarray] = []
        self.counts: list[np.ndarray] = []
        self.src_index: list[np.ndarray] = []
        self.src_weight: list[np.ndarray] = []

    def add(self, video_id: int, positions, sources=None) -> None:
        """``sources``: None (every kept token is itself) or a list aligned with ``positions`` of
        ``None`` / ``(indices, weights)`` pairs."""
        positions = np.asarray(positions, dtype=np.int64).reshape(-1)
        if sources is None:
            sources = [None] * len(positions)
        counts, idx, wts = [], [], []
        for p, src in zip(positions, sources):
            if src is None:
                counts.append(1)
                idx.append(np.asarray([p], dtype=np.int64))
                wts.append(np.ones(1, dtype=np.float64))
            else:
                i = np.asarray(src[0], dtype=np.int64).reshape(-1)
                w = np.asarray(src[1], dtype=np.float64).reshape(-1)
                counts.append(len(i))
                idx.append(i)
                wts.append(w / w.sum())
        self.add_csr(video_id, positions, np.asarray(counts, dtype=np.int64),
                     np.concatenate(idx) if idx else np.zeros(0, np.int64),
                     np.concatenate(wts) if wts else np.zeros(0))

    def add_csr(self, video_id: int, positions, counts, src_index, src_weight) -> None:
        self.video_ids.append(int(video_id))
        self.n_keep.append(self.n_keep[-1] + len(positions))
        self.positions.append(np.asarray(positions, dtype=np.int64))
        self.counts.append(np.asarray(counts, dtype=np.int64))
        self.src_index.append(np.asarray(src_index, dtype=np.int64))
        self.src_weight.append(np.asarray(src_weight, dtype=np.float32))

    def save(self, path: str | Path) -> None:
        counts = np.concatenate(self.counts) if self.counts else np.zeros(0, np.int64)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:  # keep the exact file name (np.savez would append .npz)
            np.savez(fh,
                     video_ids=np.asarray(self.video_ids, dtype=np.int64),
                     keep_ptr=np.asarray(self.n_keep, dtype=np.int64),
                     positions=np.concatenate(self.positions) if self.positions else np.zeros(0, np.int64),
                     src_ptr=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
                     src_index=np.concatenate(self.src_index) if self.src_index else np.zeros(0, np.int64),
                     src_weight=np.concatenate(self.src_weight) if self.src_weight else np.zeros(0, np.float32))
