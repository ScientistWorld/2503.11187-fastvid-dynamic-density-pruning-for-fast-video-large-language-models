"""Build the hidden held-out inputs: sampled frames of every test video, encrypted.

    python eval/test/build_test_set.py [--limit N]

Reads ``eval/test/assets/test_videos.json`` (videos fetched by
``scripts/download.sh`` into ``eval/test/downloads/videos/``), samples 32 frames
per video exactly like the train builder (lmms-eval's uniform
``linspace(0, n - 1, 32)`` indices, MVBench bounds, 384 x 384 bicubic) and writes

    eval/test/cache/test_frames_XXX.enc          encrypted (V, 32, 384, 384, 3) uint8 shards
    eval/test/assets/test_frames_manifest.json   video keys per shard, videos that failed to decode
    eval/test/assets/test_fingerprint.npz        per-frame mean colour of every video (integrity check)

The video tokens are computed from these frames inside the hidden evaluator, so
no method-visible file holds them.  Shards that exist are kept (resumable).
Self-contained: shares no code with data/ or eval/train/.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing as mp
import os
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
CACHE = HERE / "cache"
VIDEOS = HERE / "downloads" / "videos"
FRAMES = 32
SIZE = 384
SHARD = 96
TEST_KEY = 0x5F3A1C9E77B2D4086E1F2A3B4C5D6E7F  # must match eval/test/evaluate.py
CHUNK = 1 << 24


def _keystream(n: int, tag: str, chunk: int) -> np.ndarray:
    tag_int = int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "little")
    seed = [TEST_KEY & ((1 << 64) - 1), TEST_KEY >> 64, tag_int, chunk]
    return np.frombuffer(np.random.Generator(np.random.PCG64(seed)).bytes(n), dtype=np.uint8)


def encrypt_to(data: bytes, tag: str, dst: Path) -> None:
    tmp = dst.with_name(dst.name + ".part")
    with tmp.open("wb") as fh:
        for c, s in enumerate(range(0, len(data), CHUNK)):
            arr = np.frombuffer(data[s:s + CHUNK], dtype=np.uint8)
            fh.write(np.bitwise_xor(arr, _keystream(len(arr), tag, c)).tobytes())
    os.replace(tmp, dst)


def _resize(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB").resize((SIZE, SIZE), Image.BICUBIC), dtype=np.uint8)


def _frames_folder(folder: Path, n: int, start, end, fps) -> np.ndarray:
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not files:
        raise ValueError(f"no frames in {folder}")
    lo, hi = 0, len(files) - 1
    if start is not None and fps:
        lo = min(hi, max(0, int(round(start * fps)) - 1))
        hi = max(lo, min(hi, int(round(end * fps)) - 1))
    idx = np.linspace(lo, hi, n, dtype=int)
    return np.stack([_resize(Image.open(files[i])) for i in idx])


def _video(path: Path, n: int, start, end) -> np.ndarray:
    import av

    with av.open(str(path)) as cont:
        st = cont.streams.video[0]
        st.thread_type = "AUTO"
        fps = float(st.average_rate or st.guessed_rate or 25.0)
        tb = float(st.time_base)
        t0 = float(st.start_time * st.time_base) if st.start_time is not None else 0.0
        total = int(st.frames or 0)
        if total <= 0:
            dur = float(st.duration * st.time_base) if st.duration else float(cont.duration or 0) / 1e6
            total = max(1, int(dur * fps))
        lo, hi = 0, total - 1
        if start is not None:
            lo = min(hi, max(0, int(round(start * fps))))
            hi = max(lo, min(hi, int(round(end * fps))))
        idx = np.linspace(lo, hi, n, dtype=int)
        targets = t0 + idx / fps
        out, it, cur, last = [], None, -1e18, None
        for t in targets:
            if it is None or t - cur > 2.0:
                cont.seek(max(0, int((t - 0.001) / tb)), stream=st, backward=True, any_frame=False)
                it = cont.decode(st)
                cur = -1e18
            frame = last
            for fr in it:
                if fr.pts is not None:
                    cur = float(fr.pts * tb)
                frame = fr
                if cur >= t - 0.5 / fps:
                    break
            if frame is None:
                raise ValueError(f"could not decode a frame of {path}")
            last = frame
            out.append(_resize(frame.to_image()))
    return np.stack(out)


def sample_frames(video: dict) -> np.ndarray:
    path = VIDEOS / video["bench"] / video["file"]
    if video["kind"] == "frames":
        return _frames_folder(path, FRAMES, video.get("start"), video.get("end"), video.get("fps"))
    return _video(path, FRAMES, video.get("start"), video.get("end"))


def _decode(v: dict):
    try:
        return v, sample_frames(v), None
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        return v, None, f"{type(exc).__name__}: {exc}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N videos of each benchmark (smoke tests)")
    args = ap.parse_args()
    videos = sorted(json.loads((ASSETS / "test_videos.json").read_text()), key=lambda v: v["key"])
    if args.limit:  # smoke tests: the first N videos of every benchmark
        per: dict = {}
        videos = [v for v in videos if per.setdefault(v["bench"], []).append(v) or len(per[v["bench"]]) <= args.limit]
    CACHE.mkdir(parents=True, exist_ok=True)
    man_path = ASSETS / "test_frames_manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
    if manifest.get("keys") != [v["key"] for v in videos]:
        manifest = {"keys": [v["key"] for v in videos], "frames": FRAMES, "size": SIZE, "shards": {}, "failed": {}}
    fp_path = ASSETS / "test_fingerprint.npz"
    fps: dict[str, np.ndarray] = {}
    if fp_path.exists() and manifest["shards"]:
        with np.load(fp_path, allow_pickle=False) as z:
            fps = {str(k): z["fingerprint"][i] for i, k in enumerate(z["keys"])}

    pool = mp.Pool(max(1, min(4, (os.cpu_count() or 1))))
    n_shards = (len(videos) + SHARD - 1) // SHARD
    for s in range(n_shards):
        dst = CACHE / f"test_frames_{s:03d}.enc"
        if dst.exists() and str(s) in manifest["shards"]:
            continue
        t0 = time.time()
        keys, frames = [], []
        for v, fr, err in pool.imap(_decode, videos[s * SHARD:(s + 1) * SHARD]):
            if err is not None:
                manifest["failed"][v["key"]] = err
                print(f"  {v['key']}: FAILED {err}", flush=True)
                continue
            keys.append(v["key"])
            frames.append(fr)
            fps[v["key"]] = fr.reshape(FRAMES, -1, 3).mean(axis=1).astype(np.float32)
        buf = io.BytesIO()
        np.savez(buf, frames=np.stack(frames), keys=np.asarray(keys))
        encrypt_to(buf.getvalue(), f"test/frames/{s}", dst)
        manifest["shards"][str(s)] = keys
        man_path.write_text(json.dumps(manifest, indent=0))
        ks = sorted(fps)
        np.savez(fp_path, keys=np.asarray(ks), fingerprint=np.stack([fps[k] for k in ks]))
        print(f"test shard {s + 1}/{n_shards}: {len(keys)} videos in {time.time() - t0:.0f}s", flush=True)
    pool.close()
    print(f"held-out split: {sum(len(v) for v in manifest['shards'].values())} videos, {len(manifest['failed'])} failed")


if __name__ == "__main__":
    main()
