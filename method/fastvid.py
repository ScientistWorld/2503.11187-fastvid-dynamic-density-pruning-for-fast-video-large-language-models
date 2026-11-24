"""FastVID: Dynamic Density Pruning (Shen et al., 2025) on LLaVA-OneVision video tokens.

Follows the official LLaVA-OneVision implementation
(``method/FastVID_official/fastvid_llavaonevision/LLaVA-NeXT/llava/model/language_model/modeling_qwen2.py``):

1. DySeg   - cosine transition similarity of the global frame features; a segment
             boundary after the c-1 least similar transitions and after every
             transition below tau (Eq. 1-2).
2. STPrune - every frame keeps r*N tokens: (1-d) share by ATS, d share by DTM.
   * ATS   - per frame the tokens with the highest [CLS] attention of the SigLIP head.
   * DTM   - anchor frames every p frames counted back from the segment end, each
             with (d r N * P) // ceil(P/p) anchors; anchors are the density peaks
             (rho * delta, kNN k = 4, Euclidean distance / sqrt(D); Eq. 3-4) among the
             anchor frame's non-ATS tokens; every non-ATS token of the segment is
             assigned to its most cosine-similar anchor of each anchor frame;
             anchor-centric aggregation a* = w a + (1 - w) mean(assigned),
             w = max(beta, 1 / (n + 1)) (Eq. 5); merged tokens keep the anchor's position.
   (Single-frame segments run DTM on the frame itself, as in the official code.)

Paper settings: c = 8, tau = 0.9, d = 0.4, p = 4, beta = 0.6.  The official code adds
1e-6 uniform noise to the densities to break ties; this implementation breaks ties
deterministically instead.  Runs on the GPU when one is available.

Ablations / variants: ``--segmentation fixed`` (fixed-interval segments, Table 8),
``--d 0`` (ATS only) and ``--d 1`` (DTM only, Table 6), and ``--ats segment``
(ATS budget pooled over each segment with near-duplicate suppression; not in the paper).

    python method/fastvid.py --input DIR --output OUT.npz [--d 0.4 ...]
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch  # noqa: E402

torch.use_deterministic_algorithms(True, warn_only=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.pruning_io import OutputWriter, load_inputs  # noqa: E402


@dataclass
class Config:
    c: int = 8
    tau: float = 0.90
    d: float = 0.40
    p: int = 4
    beta: float = 0.60
    knn_k: int = 4
    segmentation: str = "dyseg"   # "dyseg" (paper) or "fixed"
    fixed_interval: int = 4
    ats: str = "frame"            # "frame" (paper) or "segment" (variant)
    ats_dedup: float = 0.9        # cosine threshold of the segment-level ATS variant


def dyseg(g: torch.Tensor, c: int, tau: float) -> list[int]:
    gn = g / g.norm(dim=1, keepdim=True).clamp_min(1e-12)
    sim = (gn[:-1] * gn[1:]).sum(dim=1)
    cuts = set()
    if c > 1 and sim.numel():
        cuts.update(torch.topk(sim, min(c - 1, sim.numel()), largest=False).indices.tolist())
    cuts.update(torch.nonzero(sim < tau).flatten().tolist())
    bounds = [-1] + sorted(cuts) + [g.shape[0] - 1]
    return [b - a for a, b in zip(bounds[:-1], bounds[1:]) if b > a]


def density_scores(x: torch.Tensor, valid: torch.Tensor, k: int) -> torch.Tensor:
    """rho * delta (Eq. 3-4) per frame among the valid (non-ATS) tokens; -inf elsewhere."""
    F_, N, D = x.shape
    dist = torch.cdist(x, x) / math.sqrt(D)                                  # (F, N, N)
    pair = valid[:, :, None] & valid[:, None, :]
    inf = torch.tensor(float("inf"), device=x.device)
    near = torch.topk(torch.where(pair, dist, inf), min(k, N), dim=-1, largest=False).values
    rho = torch.exp(-(near ** 2).mean(dim=-1))
    rho = torch.where(valid, rho, torch.full_like(rho, -1.0))
    dist_max = torch.where(pair, dist, -inf).flatten(1).max(dim=1).values      # (F,)
    higher = (rho[:, None, :] > rho[:, :, None]) & valid[:, None, :]
    delta = torch.where(higher, dist, dist_max[:, None, None]).min(dim=-1).values
    return torch.where(valid, delta * rho, -inf)


def merge_into(anchor_flat: torch.Tensor, pool_flat: torch.Tensor, xs: torch.Tensor, beta: float, out: dict) -> None:
    """Assign every pool token to its most similar anchor and record the anchor-centric merge weights."""
    a = xs[anchor_flat]
    b = xs[pool_flat]
    an = a / a.norm(dim=1, keepdim=True).clamp_min(1e-12)
    bn = b / b.norm(dim=1, keepdim=True).clamp_min(1e-12)
    assign = torch.argmax(bn @ an.T, dim=1).cpu().numpy()
    pool = pool_flat.cpu().numpy()
    anchors = anchor_flat.cpu().numpy()
    order = np.argsort(assign, kind="stable")
    counts = np.bincount(assign, minlength=len(anchors))
    starts = np.concatenate([[0], np.cumsum(counts)])
    for j, ap in enumerate(anchors):
        members = pool[order[starts[j]:starts[j + 1]]]
        n = len(members)
        if n == 0:
            out["pos"].append(ap)
            out["cnt"].append(1)
            out["idx"].append(np.asarray([ap]))
            out["w"].append(np.ones(1))
            continue
        w_anchor = max(beta, 1.0 / (n + 1))
        others = members[members != ap]
        w_self = w_anchor + (1.0 - w_anchor) / n * (n - len(others))
        out["pos"].append(ap)
        out["cnt"].append(1 + len(others))
        out["idx"].append(np.concatenate([[ap], others]))
        out["w"].append(np.concatenate([[w_self], np.full(len(others), (1.0 - w_anchor) / n)]))


def segment_ats(xf: torch.Tensor, att: torch.Tensor, s: int, e: int, budget: int, thr: float) -> list[int]:
    """Variant: highest-attention tokens of the whole segment, skipping near-duplicates of already chosen ones."""
    N = att.shape[1]
    scores = att[s:e].flatten()
    cand = torch.argsort(scores, descending=True)[: min(scores.numel(), 8 * budget)]
    flat = s * N + cand
    v = xf[flat]
    v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-12)
    sim = (v @ v.T).cpu().numpy()
    chosen, suppressed = [], np.zeros(len(cand), dtype=bool)
    for i in range(len(cand)):
        if suppressed[i]:
            continue
        chosen.append(i)
        if len(chosen) == budget:
            break
        suppressed |= sim[i] > thr
    if len(chosen) < budget:
        taken = set(chosen)
        chosen += [i for i in range(len(cand)) if i not in taken][: budget - len(chosen)]
    return flat[chosen].tolist()


def prune_video(x: torch.Tensor, g: torch.Tensor, att: torch.Tensor, ratio: float, cfg: Config) -> dict:
    F_, N, D = x.shape
    xs = x.reshape(F_ * N, D)
    retain = int(N * ratio)
    n_sal = retain - int(retain * cfg.d)
    n_ctx = retain - n_sal
    if cfg.segmentation == "fixed":
        sizes = [min(cfg.fixed_interval, F_ - s) for s in range(0, F_, cfg.fixed_interval)]
    else:
        sizes = dyseg(g, cfg.c, cfg.tau)
    starts = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    out = {"pos": [], "cnt": [], "idx": [], "w": []}

    # ATS
    sal = torch.zeros(F_, N, dtype=torch.bool, device=x.device)
    if n_sal > 0:
        if cfg.ats == "segment":
            for s, e in zip(starts[:-1], starts[1:]):
                for flat in segment_ats(xs, att, int(s), int(e), n_sal * int(e - s), cfg.ats_dedup):
                    sal[flat // N, flat % N] = True
        else:
            top = torch.topk(att, n_sal, dim=1).indices
            sal.scatter_(1, top, True)
    for flat in torch.nonzero(sal.flatten()).flatten().tolist():
        out["pos"].append(flat)
        out["cnt"].append(1)
        out["idx"].append(np.asarray([flat]))
        out["w"].append(np.ones(1))
    if n_ctx <= 0:
        return out

    # DTM
    valid = ~sal
    xf = xs.float()
    score = density_scores(xf.view(F_, N, D), valid, cfg.knn_k)
    for s, e in zip(starts[:-1], starts[1:]):
        s, e = int(s), int(e)
        length = e - s
        n_anchor_frames = (length + cfg.p - 1) // cfg.p
        per_anchor = (n_ctx * length) // n_anchor_frames
        anchor_frames = [f for f in range(s, e) if (e - 1 - f) % cfg.p == 0]
        if per_anchor == n_ctx:      # single-frame path of the official code
            pools = {f: f for f in anchor_frames}
        else:
            pools = {f: None for f in anchor_frames}
        seg_pool = torch.nonzero(valid[s:e].flatten()).flatten() + s * N
        for af in anchor_frames:
            k = min(per_anchor, int(valid[af].sum().item()))
            if k <= 0:
                continue
            top = torch.topk(score[af], k).indices
            anchors = af * N + top
            pool = (torch.nonzero(valid[af]).flatten() + af * N) if pools[af] is not None else seg_pool
            merge_into(anchors, pool, xf, cfg.beta, out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--c", type=int, default=8)
    ap.add_argument("--tau", type=float, default=0.90)
    ap.add_argument("--d", type=float, default=0.40)
    ap.add_argument("--p", type=int, default=4)
    ap.add_argument("--beta", type=float, default=0.60)
    ap.add_argument("--knn-k", type=int, default=4)
    ap.add_argument("--segmentation", choices=["dyseg", "fixed"], default="dyseg")
    ap.add_argument("--ats", choices=["frame", "segment"], default="frame")
    ap.add_argument("--ats-dedup", type=float, default=0.9)
    args = ap.parse_args()
    cfg = Config(args.c, args.tau, args.d, args.p, args.beta, args.knn_k, args.segmentation, 4, args.ats, args.ats_dedup)
    task, arr = load_inputs(args.input)
    ratio = float(task["retention_ratio"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    writer = OutputWriter()
    with torch.no_grad():
        for v in range(arr["token_features"].shape[0]):
            x = torch.from_numpy(arr["token_features"][v]).to(dev)
            if dev == "cpu":
                x = x.float()
            g = torch.from_numpy(arr["frame_features"][v]).to(dev).float()
            att = torch.from_numpy(arr["salience"][v]).to(dev).float()
            o = prune_video(x, g, att, ratio, cfg)
            writer.add_csr(int(arr["video_ids"][v]), np.asarray(o["pos"], dtype=np.int64),
                           np.asarray(o["cnt"], dtype=np.int64),
                           np.concatenate(o["idx"]).astype(np.int64), np.concatenate(o["w"]))
    writer.save(args.output)


if __name__ == "__main__":
    main()
