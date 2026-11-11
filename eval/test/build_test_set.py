"""Build the held-out test split.  Lives with the hidden evaluator.

The held-out split is composed by the public builder in ``data/video_builder.py``
from COCO val2017 images with odd ids, using seeds that exist only in this file.
What it writes:

* ``data/downloads/<experiment>_test_inputs.enc``  the method-visible inputs
  (tokens, head attention, frame features), stored encrypted with a key that
  exists only in this file.  The hidden evaluator decrypts them into a temporary
  directory at test time and runs every registered method on them, so a method
  never sees the held-out instances before it is scored;
* ``eval/test/assets/<experiment>_labels.npz``      object-instance labels;
* ``eval/test/assets/<experiment>_fingerprint.npz`` a coarse fingerprint of the
  inputs used to reject a replaced or corrupted input file.

``--inputs-only`` rebuilds just the encrypted inputs (used when a fresh clone
lacks them); labels and fingerprints are committed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.video_builder import DOWNLOADS, EXPERIMENTS, CocoIndex, SiglipEncoder, build_split, npz_bytes  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"
TEST_KEY = 198771582088078674049703940191352292140
TEST_SEEDS = {"video_token_pruning_r10": 7105222355957201470, "long_video_pruning_r05": 3539165070765859353}
TEST_VIDEOS = {"video_token_pruning_r10": 48, "long_video_pruning_r05": 24}
TEST_ID_OFFSET = {"video_token_pruning_r10": 5000, "long_video_pruning_r05": 7000}
FINGERPRINT_DIMS = 8


def keystream(n: int, experiment: str) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64([TEST_KEY & ((1 << 64) - 1), TEST_KEY >> 64, len(experiment)]))
    return np.frombuffer(rng.bytes(n), dtype=np.uint8)


def encrypt(raw: bytes, experiment: str) -> bytes:
    data = np.frombuffer(raw, dtype=np.uint8)
    return np.bitwise_xor(data, keystream(len(data), experiment)).tobytes()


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()

    enc_paths = {name: DOWNLOADS / f"{name}_test_inputs.enc" for name in EXPERIMENTS}
    lab_paths = {name: ASSETS / f"{name}_labels.npz" for name in EXPERIMENTS}
    fp_paths = {name: ASSETS / f"{name}_fingerprint.npz" for name in EXPERIMENTS}
    have_inputs = all(p.exists() for p in enc_paths.values())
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
    for name, spec in EXPERIMENTS.items():
        n = TEST_VIDEOS[name]
        rng = np.random.default_rng(TEST_SEEDS[name])
        ids = [TEST_ID_OFFSET[name] + i for i in range(n)]
        print(f"building {name} test: {n} videos x {spec['frames']} frames", flush=True)
        inputs, labels = build_split(coco, encoder, rng, pool, used, n, spec["frames"], spec["shots"], video_ids=ids)
        inputs["retention_ratio"] = np.asarray(spec["retention"], dtype=np.float64)
        inputs["budget_tokens"] = np.asarray(int(spec["retention"] * spec["frames"] * 196), dtype=np.int64)
        inputs["experiment"] = np.asarray(name)
        enc_paths[name].parent.mkdir(parents=True, exist_ok=True)
        enc_paths[name].write_bytes(encrypt(npz_bytes(inputs), name))
        if not args.inputs_only:
            np.savez_compressed(lab_paths[name], **labels)
            np.savez_compressed(fp_paths[name], **fingerprint(inputs))
        print(f"wrote {enc_paths[name]}", flush=True)


if __name__ == "__main__":
    main()
