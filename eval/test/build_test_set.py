"""Build the held-out test split.  Lives with the hidden evaluator.

The held-out split is composed by the public builder in ``data/video_builder.py``
from COCO val2017 images with odd ids, using seeds that exist only in this file.
Every experiment is written in shards of ``SHARD_VIDEOS`` videos so that neither
the builder nor the evaluator ever holds more than one shard of tokens in memory.
What it writes:

* ``data/downloads/<experiment>_test_inputs_<shard>.enc``  the method-visible
  inputs of one shard (tokens, head attention, frame features), stored
  encrypted with a key that exists only in ``eval/test``.  The hidden evaluator
  decrypts a shard into a temporary directory at test time and runs every
  registered method on it, so a method never sees the held-out instances before
  it is scored;
* ``eval/test/assets/<experiment>_labels.enc``  object-instance labels of all
  shards, also encrypted at rest (a method that searches the file system for
  label files at test time finds nothing it can read);
* ``eval/test/assets/<experiment>_fingerprint.npz`` a coarse per-shard
  fingerprint of the inputs used to reject a replaced or corrupted input file.

``--inputs-only`` rebuilds just the encrypted inputs (used when a fresh clone
lacks them); labels and fingerprints are committed.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.video_builder import DOWNLOADS, EXPERIMENTS, TOKENS_PER_FRAME, CocoIndex, SiglipEncoder, build_split, npz_bytes  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"
TEST_KEY = 198771582088078674049703940191352292140
TEST_SEEDS = {"video_token_pruning_r10": 7105222355957201470, "long_video_pruning_r10": 3539165070765859353}
TEST_VIDEOS = {"video_token_pruning_r10": 96, "long_video_pruning_r10": 96}
SHARD_VIDEOS = 24
TEST_ID_OFFSET = {"video_token_pruning_r10": 5000, "long_video_pruning_r10": 7000}
FINGERPRINT_DIMS = 8
CHUNK = 1 << 24


# --------------------------------------------------------------------------
# At-rest encryption (XOR with a keyed PCG64 stream, generated per 16 MiB chunk)
# --------------------------------------------------------------------------


def _tag_int(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "little")


def _keystream(n: int, tag: str, chunk: int) -> np.ndarray:
    seed = [TEST_KEY & ((1 << 64) - 1), TEST_KEY >> 64, _tag_int(tag), chunk]
    return np.frombuffer(np.random.Generator(np.random.PCG64(seed)).bytes(n), dtype=np.uint8)


def xor_bytes(data: bytes, tag: str) -> bytes:
    out = bytearray(len(data))
    view = memoryview(data)
    for c, start in enumerate(range(0, len(data), CHUNK)):
        block = np.frombuffer(view[start:start + CHUNK], dtype=np.uint8)
        out[start:start + len(block)] = np.bitwise_xor(block, _keystream(len(block), tag, c)).tobytes()
    return bytes(out)


def shard_tag(experiment: str, shard: int) -> str:
    return f"{experiment}/inputs/{shard}"


def label_tag(experiment: str) -> str:
    return f"{experiment}/labels"


def n_shards(experiment: str) -> int:
    return (TEST_VIDEOS[experiment] + SHARD_VIDEOS - 1) // SHARD_VIDEOS


def input_path(experiment: str, shard: int) -> Path:
    return DOWNLOADS / f"{experiment}_test_inputs_{shard}.enc"


# --------------------------------------------------------------------------
# Fingerprints and label merging
# --------------------------------------------------------------------------


def fingerprint(inputs: dict) -> dict:
    rng = np.random.default_rng(TEST_KEY & 0xFFFFFFFF)
    dim = inputs["token_features"].shape[-1]
    proj = rng.standard_normal((dim, FINGERPRINT_DIMS)).astype(np.float32) / np.sqrt(dim)
    tok_mean = inputs["token_features"].mean(axis=2, dtype=np.float32)          # [V, F, D]
    gdim = inputs["frame_features"].shape[-1]
    gproj = rng.standard_normal((gdim, FINGERPRINT_DIMS)).astype(np.float32) / np.sqrt(gdim)
    return {
        "video_ids": inputs["video_ids"],
        "shape": np.asarray(inputs["token_features"].shape, dtype=np.int64),
        "token_mean_proj": tok_mean @ proj,
        "frame_feature_proj": inputs["frame_features"].astype(np.float32) @ gproj,
        "salience_max": inputs["salience"].astype(np.float32).max(axis=2),
    }


def merge_labels(parts: list[dict]) -> dict:
    out = {}
    for key in parts[0]:
        arrays = [p[key] for p in parts]
        if arrays[0].ndim == 2 and key in ("instance_category", "shot_image_id", "shot_motion"):
            width = max(a.shape[1] for a in arrays)
            arrays = [np.pad(a, ((0, 0), (0, width - a.shape[1])), constant_values=-1) for a in arrays]
        out[key] = np.concatenate(arrays, axis=0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()

    enc_paths = [input_path(name, s) for name in EXPERIMENTS for s in range(n_shards(name))]
    lab_paths = {name: ASSETS / f"{name}_labels.enc" for name in EXPERIMENTS}
    fp_paths = {name: ASSETS / f"{name}_fingerprint.npz" for name in EXPERIMENTS}
    have_inputs = all(p.exists() for p in enc_paths)
    have_assets = all(p.exists() for p in lab_paths.values()) and all(p.exists() for p in fp_paths.values())
    if not args.force and have_inputs and (have_assets or args.inputs_only):
        print("test split already built")
        return

    coco = CocoIndex()
    pool = coco.eligible(parity=1)
    print(f"test image pool: {len(pool)} images")
    encoder = SiglipEncoder()
    used: set[int] = set()
    ASSETS.mkdir(parents=True, exist_ok=True)
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    for name, spec in EXPERIMENTS.items():
        rng = np.random.default_rng(TEST_SEEDS[name])
        budget = spec["frames"] * int(spec["retention"] * TOKENS_PER_FRAME)
        label_parts, fps = [], {}
        for s in range(n_shards(name)):
            first = s * SHARD_VIDEOS
            n = min(SHARD_VIDEOS, TEST_VIDEOS[name] - first)
            ids = [TEST_ID_OFFSET[name] + first + i for i in range(n)]
            print(f"building {name} test shard {s}: {n} videos x {spec['frames']} frames", flush=True)
            inputs, labels = build_split(coco, encoder, rng, pool, used, n, spec["frames"], spec["shots"], video_ids=ids)
            inputs["retention_ratio"] = np.asarray(spec["retention"], dtype=np.float64)
            inputs["budget_tokens"] = np.asarray(budget, dtype=np.int64)
            inputs["experiment"] = np.asarray(name)
            input_path(name, s).write_bytes(xor_bytes(npz_bytes(inputs), shard_tag(name, s)))
            for key, value in fingerprint(inputs).items():
                fps[f"{s}/{key}"] = value
            label_parts.append(labels)
            del inputs
            print(f"wrote {input_path(name, s)}", flush=True)
        if not args.inputs_only:
            buf = io.BytesIO()
            np.savez_compressed(buf, **merge_labels(label_parts))
            lab_paths[name].write_bytes(xor_bytes(buf.getvalue(), label_tag(name)))
            np.savez_compressed(fp_paths[name], **fps)
            print(f"wrote {lab_paths[name]} and {fp_paths[name]}", flush=True)
    for stale in list(ASSETS.glob("*_labels.npz")) + [p for p in DOWNLOADS.glob("*_test_inputs.enc")]:
        stale.unlink()


if __name__ == "__main__":
    main()
