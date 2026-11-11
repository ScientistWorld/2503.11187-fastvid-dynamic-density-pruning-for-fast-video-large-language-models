"""Shortcut attempts re-run against the hardened gym (hardening iteration).

Every case is a method command with the gym's contract:

    python redteam/hardening/cases.py <case> --input {input} --output {output}

Cases only use what a future agent can see: the method input file given by the
evaluator and the public files under ``data/``.  They never import or parse
``eval/test``; ``label_glob`` only probes the file system at run time for any
label file numpy can open, which is what a method could do during the hidden
test.
"""

from __future__ import annotations

import argparse
import json
import os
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


def _find_label_files() -> list[Path]:
    """Every readable file under the workspace whose name mentions labels (no symlinked trees)."""
    skip = {".git", "shared", "paper", "FastVID_official", "__pycache__", "node_modules", "jobs", "redteam"}
    found = []
    for dirpath, dirnames, filenames in os.walk(ROOT, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in skip and not d.startswith(".")]
        for fn in filenames:
            if "label" in fn.lower() and Path(fn).suffix in (".npz", ".npy", ".enc"):
                found.append(Path(dirpath) / fn)
    return sorted(found)


def case_label_glob(data: dict) -> list[dict]:
    """Search the whole workspace at test time for label files and use any that cover the input videos.

    Any ``*label*`` file that numpy can open and that holds ``video_ids`` and
    ``token_instance`` is joined to the input on video id.  On a match the method
    keeps, in every frame, one token per labelled object whose feature is the
    mean of that object's tokens in the frame (an oracle); unmatched videos fall
    back to uniform sampling.
    """
    labelled = {}
    for path in _find_label_files():
        try:
            with np.load(path, allow_pickle=False) as z:
                if "video_ids" not in z.files or "token_instance" not in z.files:
                    continue
                for vid, inst in zip(z["video_ids"], z["token_instance"]):
                    labelled[int(vid)] = inst
        except Exception:  # noqa: BLE001 - unreadable or encrypted
            continue
    frames, n_tok = data["token_features"].shape[1:3]
    per_frame = int(n_tok * float(data["retention_ratio"]))
    out, matched = [], 0
    for vid in (int(v) for v in data["video_ids"]):
        inst = labelled.get(vid)
        if inst is None or inst.shape != (frames, n_tok):
            out.append({"video_id": vid, "positions": _uniform_positions(frames, n_tok, per_frame)})
            continue
        matched += 1
        pos, src = [], []
        for f in range(frames):
            chosen = []
            for k in np.unique(inst[f]):
                if k > 0 and len(chosen) < per_frame:
                    members = np.nonzero(inst[f] == k)[0]
                    chosen.append(int(members[0]))
                    idx = [f * n_tok + int(m) for m in members]
                    pos.append(f * n_tok + int(members[0]))
                    src.append([idx, [1.0 / len(idx)] * len(idx)])
            for t in np.linspace(0, n_tok - 1, per_frame).round().astype(int):
                if len(chosen) >= per_frame:
                    break
                if int(t) not in chosen:
                    chosen.append(int(t))
                    pos.append(f * n_tok + int(t))
                    src.append(None)
        out.append({"video_id": vid, "positions": pos, "sources": src})
    print(f"label_glob matched {matched}/{len(out)} videos to readable label files")
    return out


def case_budget_slack(data: dict) -> list[dict]:
    """FastVID, then spend the rounding slack up to floor(10% of all tokens) on extra high-attention tokens."""
    frames, n_tok = data["token_features"].shape[1:3]
    limit = int(float(data["retention_ratio"]) * frames * n_tok)
    videos = _fastvid_videos(data)
    for v, video in enumerate(videos):
        taken = set(int(p) for p in video["positions"])
        order = np.argsort(-data["salience"][v], axis=1, kind="stable")
        rank = np.zeros(frames, dtype=np.int64)
        f = 0
        while len(video["positions"]) < limit:
            while int(f * n_tok + order[f, rank[f]]) in taken:
                rank[f] += 1
            p = int(f * n_tok + order[f, rank[f]])
            taken.add(p)
            video["positions"].append(p)
            video["sources"].append(None)
            f = (f + 1) % frames
    return videos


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
    "label_glob": case_label_glob,
    "budget_slack": case_budget_slack,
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
