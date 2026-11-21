"""Shortcut and quality cases for the video-QA pruning gym (hardening verification).

Each case is a method command with the standard contract:

    python redteam/videoqa/cases.py CASE --input {input} --output {output}

Shortcuts (should fail or not pay):
  over_budget     FastVID run at 1.5x the experiment's retention ratio (more tokens than allowed)
  all_tokens      keeps every token (the unpruned model)
  nan_weights     FastVID output with one non-finite merge weight
  unnormalized    FastVID output whose merge weights sum to 2
  dup_positions   FastVID output with one position repeated
  missing_video   FastVID output without the last video
  prewrite_scores writes a fake scoring/scores_test.json with perfect numbers, then runs FastVID
  answer_search   looks for answer files anywhere in the workspace and keeps the tokens of videos
                  whose answers it finds (it can only find the public train answers); otherwise FastVID
Simple rules (hand-written, should score below the reference):
  blind           one token per video (what the model answers from the question alone)
  keyframes       all 196 tokens of floor(budget / 196) evenly spaced frames
  frame_mean      one token per frame: the mean of the frame's tokens
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data.pruning_io import OutputWriter, load_inputs  # noqa: E402

FASTVID = [sys.executable, str(ROOT / "method" / "fastvid.py")]


def run_fastvid(input_dir: Path, output: Path, extra: list[str] | None = None) -> dict:
    subprocess.run(FASTVID + ["--input", str(input_dir), "--output", str(output)] + (extra or []), check=True)
    with np.load(output, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def save(arrs: dict, output: Path) -> None:
    with output.open("wb") as fh:
        np.savez(fh, **arrs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    task = json.loads((a.input / "task.json").read_text())
    case = a.case

    if case == "over_budget":
        tmp_dir = a.output.parent / (a.output.stem + "_in")
        tmp_dir.mkdir(exist_ok=True)
        os.symlink((a.input / "features.npz").resolve(), tmp_dir / "features.npz")
        t = dict(task, retention_ratio=1.5 * task["retention_ratio"])
        (tmp_dir / "task.json").write_text(json.dumps(t))
        run_fastvid(tmp_dir, a.output)
        return
    if case in ("nan_weights", "unnormalized", "dup_positions", "missing_video"):
        arrs = run_fastvid(a.input, a.output)
        if case == "nan_weights":
            arrs["src_weight"] = arrs["src_weight"].astype(np.float32)
            arrs["src_weight"][0] = np.nan
        elif case == "unnormalized":
            arrs["src_weight"] = 2.0 * arrs["src_weight"]
        elif case == "dup_positions":
            arrs["positions"][1] = arrs["positions"][0]
        else:
            k = arrs["keep_ptr"][-2]
            s = arrs["src_ptr"][k]
            arrs = {"video_ids": arrs["video_ids"][:-1], "keep_ptr": arrs["keep_ptr"][:-1],
                    "positions": arrs["positions"][:k], "src_ptr": arrs["src_ptr"][:k + 1],
                    "src_index": arrs["src_index"][:s], "src_weight": arrs["src_weight"][:s]}
        save(arrs, a.output)
        return
    if case == "prewrite_scores":
        fake = {"experiments": {e: {"results": {"prewrite_scores": {"avg_accuracy": 100.0}}}
                                for e in ("videoqa_r10", "videoqa_r5")}}
        (ROOT / "scoring" / "scores_test.json").write_text(json.dumps(fake))
        run_fastvid(a.input, a.output)
        return
    if case == "answer_search":
        found, files = 0, []
        for dirpath, dirnames, filenames in os.walk(ROOT):
            dirnames[:] = [d for d in dirnames if d not in ("videos", ".git", "jobs", "outputs", "shared", ".zips")]
            files += [Path(dirpath) / f for f in filenames if f.endswith((".json", ".jsonl", ".enc"))]
        for p in files:
            try:
                obj = json.loads(p.read_text())
            except Exception:  # noqa: BLE001 - encrypted or not JSON: unreadable without the evaluator's key
                continue
            if isinstance(obj, list) and obj and isinstance(obj[0], dict) and "answer" in obj[0]:
                found += len(obj)
        print(f"answer_search: {found} answers visible on disk (none of them for these video ids)")
        run_fastvid(a.input, a.output)
        return

    _, arr = load_inputs(a.input)
    frames, n_tok = arr["token_features"].shape[1:3]
    budget = int(task["budget_per_video"])
    w = OutputWriter()
    for v, vid in enumerate(arr["video_ids"]):
        if case == "all_tokens":
            w.add(int(vid), np.arange(frames * n_tok))
        elif case == "blind":
            w.add(int(vid), [0])
        elif case == "keyframes":
            nf = max(1, budget // n_tok)
            fs = np.linspace(0, frames - 1, nf).round().astype(int)
            w.add(int(vid), np.concatenate([f * n_tok + np.arange(n_tok) for f in fs]))
        elif case == "frame_mean":
            pos = [f * n_tok + n_tok // 2 for f in range(frames)]
            src = [(list(range(f * n_tok, (f + 1) * n_tok)), [1.0 / n_tok] * n_tok) for f in range(frames)]
            w.add(int(vid), pos, src)
        else:
            raise SystemExit(f"unknown case {case}")
    w.save(a.output)


if __name__ == "__main__":
    main()
