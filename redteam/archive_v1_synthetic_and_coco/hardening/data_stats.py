"""Descriptive statistics of the public train split (sanity checks for the benchmark)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from method.fastvid import dyseg  # noqa: E402

OUT = Path(__file__).resolve().parent / "data_stats.json"


def main() -> None:
    stats = {}
    for lab_path in sorted((ROOT / "data" / "downloads").glob("*_train_labels.npz")):
        exp = lab_path.name.replace("_train_labels.npz", "")
        with np.load(ROOT / "data" / "downloads" / f"{exp}_train_inputs.npz") as z:
            ff, sal, tok = z["frame_features"], z["salience"], z["token_features"]
        with np.load(lab_path) as z:
            inst, shot = z["token_instance"], z["frame_shot"]
        n_shots, n_segs, within, across, sizes, on_obj, top_on_obj = [], [], [], [], [], [], []
        boundary_hit = []
        for v in range(ff.shape[0]):
            f = ff[v] / np.linalg.norm(ff[v], axis=1, keepdims=True)
            t = (f[:-1] * f[1:]).sum(1)
            cut = shot[v][1:] != shot[v][:-1]
            within += t[~cut].tolist()
            across += t[cut].tolist()
            segs = dyseg(ff[v], 8, 0.9)
            n_segs.append(len(segs))
            n_shots.append(int(len(np.unique(shot[v]))) if True else 0)
            seg_cuts = {s for s, _ in segs[1:]}
            true_cuts = {i + 1 for i in np.nonzero(cut)[0]}
            boundary_hit.append(len(seg_cuts & true_cuts) / max(1, len(true_cuts)))
            for fr in range(inst.shape[1]):
                labels = inst[v, fr]
                for k in np.unique(labels):
                    if k > 0:
                        sizes.append(int((labels == k).sum()))
                on_obj.append(float((labels > 0).mean()))
                top = np.argsort(-sal[v, fr])[:12]
                top_on_obj.append(float((labels[top] > 0).mean()))
        stats[exp] = {
            "videos": int(ff.shape[0]),
            "frames": int(ff.shape[1]),
            "mean_true_shots": float(np.mean(n_shots)),
            "mean_dyseg_segments": float(np.mean(n_segs)),
            "dyseg_recall_of_true_cuts": float(np.mean(boundary_hit)),
            "transition_cos_within_shot": [float(np.percentile(within, q)) for q in (5, 50, 95)],
            "transition_cos_across_cut": [float(np.percentile(across, q)) for q in (5, 50, 95)],
            "instance_size_tokens_quartiles": [float(np.percentile(sizes, q)) for q in (25, 50, 75)],
            "instances_per_frame": float(len(sizes) / (ff.shape[0] * ff.shape[1])),
            "fraction_tokens_on_objects": float(np.mean(on_obj)),
            "fraction_top12_attention_tokens_on_objects": float(np.mean(top_on_obj)),
            "token_feature_norm_mean": float(np.linalg.norm(tok[0].astype(np.float32), axis=-1).mean()),
        }
    OUT.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
