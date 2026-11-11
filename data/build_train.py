"""Build the public development (train) split of the video-token benchmark.

Writes, for every experiment in ``data/video_builder.EXPERIMENTS``:

* ``data/downloads/<experiment>_train_inputs.npz``  what a pruning method sees
  (SigLIP tokens, head attention, frame features, video ids);
* ``data/downloads/<experiment>_train_labels.npz``  object-instance labels used by
  ``eval/train``.

Train videos use COCO val2017 images with even ids; the held-out split uses odd
ids, so no photograph appears in both splits.  Requires the COCO and SigLIP
downloads from ``scripts/download.sh`` and torch/transformers (``environment/setup.sh``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.video_builder import DOWNLOADS, EXPERIMENTS, CocoIndex, SiglipEncoder, build_split  # noqa: E402

TRAIN_SEED = 250311187
TRAIN_VIDEOS = {"video_token_pruning_r10": 32, "long_video_pruning_r10": 16}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--videos-scale", type=float, default=1.0, help="debug: shrink the number of videos")
    args = parser.parse_args()

    targets = {name: (DOWNLOADS / f"{name}_train_inputs.npz", DOWNLOADS / f"{name}_train_labels.npz") for name in EXPERIMENTS}
    if not args.force and all(a.exists() and b.exists() for a, b in targets.values()):
        print("train split already built")
        return

    coco = CocoIndex()
    pool = coco.eligible(parity=0)
    print(f"train image pool: {len(pool)} images")
    encoder = SiglipEncoder()
    used: set[int] = set()
    for e_idx, (name, spec) in enumerate(EXPERIMENTS.items()):
        n = max(1, int(round(TRAIN_VIDEOS[name] * args.videos_scale)))
        rng = np.random.default_rng([TRAIN_SEED, e_idx])
        print(f"building {name} train: {n} videos x {spec['frames']} frames", flush=True)
        inputs, labels = build_split(coco, encoder, rng, pool, used, n, spec["frames"], spec["shots"],
                                     video_ids=list(range(n)))
        inputs["retention_ratio"] = np.asarray(spec["retention"], dtype=np.float64)
        inputs["budget_tokens"] = np.asarray(int(spec["retention"] * spec["frames"] * 196), dtype=np.int64)
        inputs["experiment"] = np.asarray(name)
        in_path, lab_path = targets[name]
        in_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(in_path, **inputs)
        np.savez_compressed(lab_path, **labels)
        print(f"wrote {in_path} and {lab_path}", flush=True)


if __name__ == "__main__":
    main()
