"""Build the public train split: sampled frames -> LLaVA-OneVision video tokens.

    python data/build_train.py [--limit N]

Reads ``data/benchmark/train_videos.json`` (videos fetched by ``scripts/download.sh``
into ``data/downloads/videos/``), samples 32 frames per video, encodes them
(``data/llava_features.py``) and writes method-input shards

    data/downloads/train/shard_XXX.npz   token_features (V, 32, 196, 3584) fp16,
                                         frame_features (V, 32, 1152), salience (V, 32, 196),
                                         video_ids (V,)
    data/downloads/train/manifest.json   video_id <-> video key, shard of each video

Shards that already exist are kept, so an interrupted build resumes.  A video
that cannot be decoded is listed under ``failed`` and its questions are dropped.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.video_frames import sample_frames  # noqa: E402

VIDEOS = ROOT / "data" / "downloads" / "videos"
OUT = ROOT / "data" / "downloads" / "train"
SHARD = 64
FRAMES = 32


def _decode(item):
    vid, v = item
    try:
        return vid, sample_frames(v, VIDEOS, FRAMES), None
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        return vid, None, f"{type(exc).__name__}: {exc}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N videos of each benchmark (smoke tests)")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    videos = json.loads((ROOT / "data" / "benchmark" / "train_videos.json").read_text())
    videos = sorted(videos, key=lambda v: v["key"])
    if args.limit:  # smoke tests: the first N videos of every benchmark
        per: dict = {}
        videos = [v for v in videos if per.setdefault(v["bench"], []).append(v) or len(per[v["bench"]]) <= args.limit]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if manifest.get("keys") != [v["key"] for v in videos]:
        manifest = {"keys": [v["key"] for v in videos], "frames": FRAMES, "shards": {}, "failed": {}}

    encoder = None
    pool = mp.Pool(max(1, min(4, (os.cpu_count() or 1))))
    n_shards = (len(videos) + SHARD - 1) // SHARD
    for s in range(n_shards):
        path = out / f"shard_{s:03d}.npz"
        if path.exists() and str(s) in manifest["shards"]:
            continue
        t0 = time.time()
        if encoder is None:
            import torch
            from data.llava_features import VideoEncoder
            encoder = VideoEncoder("cuda" if torch.cuda.is_available() else "cpu")
        ids, toks, glob, sal = [], [], [], []
        todo = list(range(s * SHARD, min(len(videos), (s + 1) * SHARD)))
        for vid, frames, err in pool.imap(_decode, [(i, videos[i]) for i in todo]):
            v = videos[vid]
            if err is not None:
                manifest["failed"][v["key"]] = err
                print(f"  {v['key']}: FAILED {err}", flush=True)
                continue
            enc = encoder.encode(frames)
            ids.append(vid)
            toks.append(enc["token_features"])
            glob.append(enc["frame_features"])
            sal.append(enc["salience"])
        tmp = out / f"shard_{s:03d}.tmp.npz"
        np.savez(tmp, token_features=np.stack(toks).astype(np.float16), frame_features=np.stack(glob).astype(np.float32),
                 salience=np.stack(sal).astype(np.float32), video_ids=np.asarray(ids, dtype=np.int64))
        os.replace(tmp, path)
        manifest["shards"][str(s)] = ids
        manifest_path.write_text(json.dumps(manifest))
        print(f"train shard {s + 1}/{n_shards}: {len(ids)} videos in {time.time() - t0:.0f}s", flush=True)
    pool.close()
    print(f"train split: {sum(len(v) for v in manifest['shards'].values())} videos, {len(manifest['failed'])} failed")


if __name__ == "__main__":
    main()
