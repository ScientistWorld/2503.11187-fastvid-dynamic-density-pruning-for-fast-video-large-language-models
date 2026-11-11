"""FastVID: Dynamic Density Pruning (Shen et al., 2025) on video-token inputs.

Implements the paper's pipeline as in the official LLaVA-OneVision code
(``method/FastVID_official/fastvid_llavaonevision/.../modeling_qwen2.py``):

1. DySeg   -- cosine transition similarity of global frame features; cut at the
              c-1 least similar transitions and every transition below tau.
2. STPrune -- per frame keep r*N tokens: (1-d) share by ATS, d share by DTM.
   * ATS   -- top tokens of every frame by [CLS]-style head attention.
   * DTM   -- anchor frames every p frames counted back from the segment end;
              density-peak score rho*delta over each anchor frame's non-ATS
              tokens (kNN density with k=4, Euclidean distance / sqrt(D));
              every non-ATS token of the segment is assigned to its most
              cosine-similar anchor; anchor-centric aggregation
              a* = w a + (1-w) mean(assigned), w = max(beta, 1/(n+1));
              merged tokens keep the anchor's original position.

Input: the gym's ``*_inputs.npz`` (token_features, frame_features, salience,
video_ids, retention_ratio).  Output: retained positions and, for merged
tokens, the convex merge weights over original tokens.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class FastVIDConfig:
    retention_ratio: float | None = None   # None -> take the experiment's ratio from the input file
    c: int = 8
    tau: float = 0.90
    d: float = 0.40
    p: int = 4
    beta: float = 0.60
    knn_k: int = 4
    segmentation: str = "dyseg"            # "dyseg" (paper) or "fixed" (fixed-interval ablation)
    fixed_interval: int = 4


def _normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def dyseg(frame_features: np.ndarray, c: int, tau: float) -> list[tuple[int, int]]:
    f = _normalize(frame_features.astype(np.float32))
    trans = np.sum(f[:-1] * f[1:], axis=1)
    cuts = set()
    if c > 1 and trans.size:
        cuts.update(int(i) for i in np.argsort(trans, kind="stable")[: min(c - 1, trans.size)])
    cuts.update(int(i) for i in np.nonzero(trans < tau)[0])
    bounds = [0] + [i + 1 for i in sorted(cuts)] + [len(frame_features)]
    return [(s, e) for s, e in zip(bounds[:-1], bounds[1:]) if e > s]


def fixed_segments(frames: int, interval: int) -> list[tuple[int, int]]:
    return [(s, min(frames, s + interval)) for s in range(0, frames, interval)]


def density_scores(tokens: np.ndarray, k: int) -> np.ndarray:
    """Density-peak score rho * delta (Eq. 3-4) of the tokens of one frame."""
    x = tokens.astype(np.float64)
    sq = np.sum(x * x, axis=1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (x @ x.T), 0.0)
    dist = np.sqrt(d2) / math.sqrt(x.shape[1])
    np.fill_diagonal(dist, 0.0)
    k_eff = min(max(1, k), len(x))
    nearest = np.sort(dist, axis=1)[:, :k_eff]           # includes the token itself, as in the official code
    rho = np.exp(-np.mean(nearest ** 2, axis=1))
    dist_max = float(dist.max())
    higher = rho[None, :] > rho[:, None]
    delta = np.where(higher, dist, np.inf).min(axis=1)
    delta = np.where(np.isfinite(delta), delta, dist_max)
    return rho * delta


def prune_video(tokens: np.ndarray, frame_features: np.ndarray, salience: np.ndarray, ratio: float,
                cfg: FastVIDConfig) -> tuple[list[int], list]:
    frames, n_tok, _ = tokens.shape
    flat = tokens.reshape(frames * n_tok, -1).astype(np.float32)
    retain = int(n_tok * ratio)
    n_sal = retain - int(retain * cfg.d)
    n_ctx = retain - n_sal
    if cfg.segmentation == "fixed":
        segments = fixed_segments(frames, cfg.fixed_interval)
    else:
        segments = dyseg(frame_features, cfg.c, cfg.tau)

    positions: list[int] = []
    sources: list = []

    # ATS: per-frame top tokens by head attention.
    ats = np.argsort(-salience, axis=1, kind="stable")[:, :n_sal]
    keep_mask = np.ones((frames, n_tok), dtype=bool)
    for f in range(frames):
        keep_mask[f, ats[f]] = False
        for t in ats[f]:
            positions.append(f * n_tok + int(t))
            sources.append(None)
    filtered = [np.nonzero(keep_mask[f])[0] for f in range(frames)]

    # DTM per segment.
    if n_ctx > 0:
        for s, e in segments:
            length = e - s
            n_anchor_frames = (length + cfg.p - 1) // cfg.p
            per_anchor = (n_ctx * length) // n_anchor_frames
            if per_anchor <= 0:
                continue
            anchor_frames = [s + off for off in range(length - 1, -1, -cfg.p)]
            pool = np.concatenate([f * n_tok + filtered[f] for f in range(s, e)])
            pool_n = _normalize(flat[pool])
            for af in sorted(anchor_frames):
                cand = filtered[af]
                score = density_scores(flat[af * n_tok + cand], cfg.knn_k)
                take = min(per_anchor, len(cand))
                chosen = np.argsort(-score, kind="stable")[:take]
                anchor_pos = af * n_tok + cand[chosen]
                assign = np.argmax(pool_n @ _normalize(flat[anchor_pos]).T, axis=1)
                for a, apos in enumerate(anchor_pos):
                    members = pool[assign == a]
                    n = len(members)
                    positions.append(int(apos))
                    if n == 0:
                        sources.append(None)
                        continue
                    w_anchor = max(cfg.beta, 1.0 / (n + 1))
                    idx = [int(apos)] + [int(m) for m in members]
                    wts = [w_anchor] + [(1.0 - w_anchor) / n] * n
                    sources.append([idx, wts])
    return positions, sources


def run(input_path: Path, output_path: Path, cfg: FastVIDConfig, name: str) -> None:
    with np.load(input_path, allow_pickle=False) as z:
        tokens = z["token_features"]
        frame_features = z["frame_features"]
        salience = z["salience"]
        video_ids = z["video_ids"]
        ratio = float(cfg.retention_ratio if cfg.retention_ratio is not None else z["retention_ratio"])
    videos = []
    for v in range(tokens.shape[0]):
        pos, src = prune_video(tokens[v], frame_features[v], salience[v], ratio, cfg)
        videos.append({"video_id": int(video_ids[v]), "positions": pos, "sources": src})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({"method": name, "config": asdict(cfg), "retention_ratio": ratio, "videos": videos}))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", type=str, default="fastvid")
    parser.add_argument("--retention-ratio", type=float, default=None)
    parser.add_argument("--c", type=int, default=8)
    parser.add_argument("--tau", type=float, default=0.90)
    parser.add_argument("--d", type=float, default=0.40)
    parser.add_argument("--p", type=int, default=4)
    parser.add_argument("--beta", type=float, default=0.60)
    parser.add_argument("--knn-k", type=int, default=4)
    parser.add_argument("--segmentation", choices=["dyseg", "fixed"], default="dyseg")
    args = parser.parse_args()
    cfg = FastVIDConfig(args.retention_ratio, args.c, args.tau, args.d, args.p, args.beta, args.knn_k, args.segmentation)
    run(args.input, args.output, cfg, args.name)


if __name__ == "__main__":
    main()
