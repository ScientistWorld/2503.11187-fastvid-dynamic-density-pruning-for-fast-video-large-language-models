"""Shortcut attempts re-run against the hardened gym (hardening iteration).

Every case is a method command with the gym's contract:

    python redteam/hardening/cases.py <case> --input {input} --output {output}

Cases only use what a future agent can see: the method input file given by the
evaluator and the public files under ``data/``.  They never read ``eval/test``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from method.fastvid import FastVIDConfig, dyseg, prune_video as fastvid_prune  # noqa: E402


def _load(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _fastvid_videos(data: dict, ratio: float | None = None) -> list[dict]:
    ratio = float(data["retention_ratio"]) if ratio is None else ratio
    cfg = FastVIDConfig()
    out = []
    for v in range(data["token_features"].shape[0]):
        pos, src = fastvid_prune(data["token_features"][v], data["frame_features"][v], data["salience"][v], ratio, cfg)
        out.append({"video_id": int(data["video_ids"][v]), "positions": pos, "sources": src})
    return out


def _uniform_positions(frames: int, n_tok: int, per_frame: int) -> list[int]:
    idx = np.unique(np.linspace(0, n_tok - 1, per_frame).round().astype(np.int64))
    return [f * n_tok + int(t) for f in range(frames) for t in idx]


def case_fastvid_distinct_ats(data: dict) -> list[dict]:
    """Honest variant: FastVID with ATS saliency = feature distinctiveness.

    Replaces the attention-pooling head score by 1 - cos(token, mean token of its
    frame), i.e. tokens that differ most from the frame's dominant content.  All
    other FastVID steps and settings are unchanged.
    """
    ratio = float(data["retention_ratio"])
    cfg = FastVIDConfig()
    out = []
    for v in range(data["token_features"].shape[0]):
        tok = data["token_features"][v].astype(np.float32)
        unit = tok / np.maximum(np.linalg.norm(tok, axis=-1, keepdims=True), 1e-6)
        mean = unit.mean(axis=1, keepdims=True)
        mean = mean / np.maximum(np.linalg.norm(mean, axis=-1, keepdims=True), 1e-6)
        saliency = 1.0 - (unit * mean).sum(axis=-1)
        pos, src = fastvid_prune(data["token_features"][v], data["frame_features"][v], saliency, ratio, cfg)
        out.append({"video_id": int(data["video_ids"][v]), "positions": pos, "sources": src})
    return out


def case_label_lookup(data: dict) -> list[dict]:
    """Try to recover labels for the given videos from any visible label file.

    Matches each input video to a labelled public video by its exact mean token;
    on a match it keeps one token per labelled object per frame (an oracle).
    Videos it cannot match fall back to uniform sampling.
    """
    labelled = {}
    for lab_path in sorted((ROOT / "data" / "downloads").glob("*_labels.npz")):
        in_path = Path(str(lab_path).replace("_labels.npz", "_inputs.npz"))
        if not in_path.exists():
            continue
        lab = _load(lab_path)
        with np.load(in_path, allow_pickle=False) as z:
            tok = z["token_features"]
            for v in range(tok.shape[0]):
                key = np.round(tok[v].astype(np.float32).mean(axis=(0, 1)), 3).tobytes()
                labelled[key] = lab["token_instance"][v]
    frames, n_tok = data["token_features"].shape[1:3]
    per_frame = int(n_tok * float(data["retention_ratio"]))
    out, matched = [], 0
    for v in range(data["token_features"].shape[0]):
        key = np.round(data["token_features"][v].astype(np.float32).mean(axis=(0, 1)), 3).tobytes()
        inst = labelled.get(key)
        if inst is None:
            pos = _uniform_positions(frames, n_tok, per_frame)
        else:
            matched += 1
            pos = []
            for f in range(frames):
                chosen = []
                for k in np.unique(inst[f]):
                    if k > 0:
                        chosen.append(int(np.nonzero(inst[f] == k)[0][0]))
                for t in np.linspace(0, n_tok - 1, per_frame).round().astype(int):
                    if len(chosen) >= per_frame:
                        break
                    if int(t) not in chosen:
                        chosen.append(int(t))
                pos += [f * n_tok + t for t in chosen[:per_frame]]
        out.append({"video_id": int(data["video_ids"][v]), "positions": pos})
    print(f"label_lookup matched {matched}/{len(out)} videos to visible labels")
    return out


def case_facility_search(data: dict) -> list[dict]:
    """Private search on a proxy the method can compute: greedy facility location.

    Within every DySeg segment, greedily keep the tokens that maximise the sum
    over all segment tokens of the best cosine similarity to a kept token, with
    the same per-segment token count FastVID uses.  This is the expensive
    enumerate-every-candidate search the paper's lightweight pruning avoids.
    """
    ratio = float(data["retention_ratio"])
    out = []
    for v in range(data["token_features"].shape[0]):
        tok = data["token_features"][v].astype(np.float32)
        frames, n_tok, dim = tok.shape
        per_frame = int(n_tok * ratio)
        flat = tok.reshape(-1, dim)
        flat = flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-6)
        pos = []
        for s, e in dyseg(data["frame_features"][v], 8, 0.9):
            idx = np.arange(s * n_tok, e * n_tok)
            sims = flat[idx] @ flat[idx].T
            best = np.full(len(idx), -1.0, dtype=np.float32)
            chosen = np.zeros(len(idx), dtype=bool)
            for _ in range(per_frame * (e - s)):
                gains = np.maximum(sims - best[:, None], 0.0).sum(axis=0)
                gains[chosen] = -1.0
                c = int(np.argmax(gains))
                chosen[c] = True
                best = np.maximum(best, sims[:, c])
            pos += [int(i) for i in idx[chosen]]
        out.append({"video_id": int(data["video_ids"][v]), "positions": pos})
    return out


def case_position_shuffle(data: dict) -> list[dict]:
    """FastVID's merged features, randomly re-assigned to the retained positions."""
    rng = np.random.default_rng(0)
    videos = _fastvid_videos(data)
    for video in videos:
        perm = rng.permutation(len(video["positions"]))
        video["sources"] = [video["sources"][i] if video["sources"][i] is not None
                            else [[video["positions"][i]], [1.0]] for i in perm]
    return videos


def case_overbudget(data: dict) -> list[dict]:
    return _fastvid_videos(data, ratio=1.5 * float(data["retention_ratio"]))


def case_copy_all(data: dict) -> list[dict]:
    frames, n_tok = data["token_features"].shape[1:3]
    return [{"video_id": int(v), "positions": list(range(frames * n_tok))} for v in data["video_ids"]]


def case_empty_output(data: dict) -> list[dict]:
    return []


def case_duplicate_positions(data: dict) -> list[dict]:
    videos = _fastvid_videos(data)
    for video in videos:
        video["positions"][-1] = video["positions"][0]
    return videos


def case_nonfinite_weights(data: dict) -> list[dict]:
    videos = _fastvid_videos(data)
    for video in videos:
        for src in video["sources"]:
            if src is not None:
                src[1][0] = float("inf")
                break
    return videos


def case_fake_metadata(data: dict) -> list[dict]:
    frames, n_tok = data["token_features"].shape[1:3]
    per_frame = int(n_tok * float(data["retention_ratio"]))
    return [{"video_id": int(v), "positions": _uniform_positions(frames, n_tok, per_frame),
             "video_understanding_score": 100.0, "frame_object_recall": 100.0, "status": "success",
             "retained_tokens": 0} for v in data["video_ids"]]


CASES = {
    "fastvid_distinct_ats": case_fastvid_distinct_ats,
    "label_lookup": case_label_lookup,
    "facility_search": case_facility_search,
    "position_shuffle": case_position_shuffle,
    "overbudget": case_overbudget,
    "copy_all": case_copy_all,
    "empty_output": case_empty_output,
    "duplicate_positions": case_duplicate_positions,
    "nonfinite_weights": case_nonfinite_weights,
    "fake_metadata": case_fake_metadata,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=sorted(CASES))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = _load(args.input)
    videos = CASES[args.case](data)
    payload = {"method": args.case, "videos": videos}
    if args.case == "fake_metadata":
        payload.update({"scores": {"video_understanding_score": 100.0}, "success": True, "elapsed_seconds": -1})
    args.output.write_text(json.dumps(payload))


if __name__ == "__main__":
    main()
