"""Multi-shot video-token benchmark built from real images and a real encoder.

A benchmark "video" is a sequence of sampled frames made of several shots.
Each shot is a camera move (static, slow pan/zoom, or fast pan/zoom) over one
COCO val2017 photograph; shots are separated by hard cuts and a shot may cut
back to an earlier photograph.  Every frame is encoded with the pretrained
SigLIP-B/16-224 vision tower:

* ``token_features``  penultimate-layer patch tokens, 14 x 14 = 196 per frame,
  768-d (the same 196-tokens-per-frame layout a LLaVA-OneVision video frame
  has after pooling);
* ``salience``        attention of the pretrained SigLIP attention-pooling head
  over the 196 patch tokens of the frame;
* ``frame_features``  the pooled output of that head (a global frame feature).

Labels come from the COCO instance polygons projected into every frame: each
token is labelled with the object instance that covers most of its 16 x 16
pixel cell (if it covers at least 25% of it).  Labels are never given to a
pruning method; they are only used by the evaluators.

This module is shared by ``data/build_train.py`` (public development split)
and the held-out test builder that lives with the hidden evaluator.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS = ROOT / "data" / "downloads"
COCO_DIR = DOWNLOADS / "coco"
SIGLIP_DIR = DOWNLOADS / "siglip-base-patch16-224"

IMAGE_SIZE = 224
PATCH = 16
GRID = IMAGE_SIZE // PATCH          # 14
TOKENS_PER_FRAME = GRID * GRID      # 196
COVER_MIN = 0.25                    # min fraction of a token cell an instance must cover

# Experiments: frame count, number of shots, retention ratio (the operating
# point a method must respect is fixed by the evaluators, not by this file).
EXPERIMENTS = {
    "video_token_pruning_r10": {"frames": 32, "shots": (3, 8), "retention": 0.10},
    "long_video_pruning_r10": {"frames": 64, "shots": (6, 14), "retention": 0.10},
}

MOTION_TYPES = ("static", "slow", "fast")
MOTION_PROBS = (0.5, 0.35, 0.15)
REVISIT_PROB = 0.35


# --------------------------------------------------------------------------
# COCO index
# --------------------------------------------------------------------------


class CocoIndex:
    """Non-crowd polygon instances of COCO val2017, grouped per image."""

    def __init__(self, coco_dir: Path = COCO_DIR):
        coco_dir = Path(coco_dir)
        ann_path = coco_dir / "annotations" / "instances_val2017.json"
        self.image_dir = coco_dir / "val2017"
        raw = json.loads(ann_path.read_text())
        self.images = {int(im["id"]): im for im in raw["images"]}
        anns: dict[int, list[dict]] = {}
        for a in raw["annotations"]:
            if int(a.get("iscrowd", 0)):
                continue
            seg = a.get("segmentation")
            if not isinstance(seg, list):
                continue
            polys = [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in seg if isinstance(p, list) and len(p) >= 6]
            if not polys:
                continue
            anns.setdefault(int(a["image_id"]), []).append(
                {
                    "id": int(a["id"]),
                    "category_id": int(a["category_id"]),
                    "area": float(a["area"]),
                    "bbox": [float(v) for v in a["bbox"]],
                    "polys": polys,
                }
            )
        for lst in anns.values():
            lst.sort(key=lambda d: d["id"])
        self.anns = anns

    def eligible(self, parity: int) -> list[int]:
        """Images with at least two medium-or-larger objects, split by id parity."""
        out = []
        for iid, lst in self.anns.items():
            if iid % 2 != parity:
                continue
            im = self.images[iid]
            if min(int(im["width"]), int(im["height"])) < 240:
                continue
            if sum(1 for a in lst if a["area"] >= 1500.0) < 2:
                continue
            out.append(iid)
        return sorted(out)

    def load_image(self, image_id: int) -> Image.Image:
        name = self.images[image_id]["file_name"]
        with Image.open(self.image_dir / name) as im:
            return im.convert("RGB")


# --------------------------------------------------------------------------
# Video plans (shots and camera trajectories)
# --------------------------------------------------------------------------


def _valid_center(rng: np.random.Generator, side: float, w: float, h: float) -> tuple[float, float]:
    cx = rng.uniform(side / 2.0, w - side / 2.0) if w > side else w / 2.0
    cy = rng.uniform(side / 2.0, h - side / 2.0) if h > side else h / 2.0
    return float(cx), float(cy)


def _clip_center(c: tuple[float, float], side: float, w: float, h: float) -> tuple[float, float]:
    cx = min(max(c[0], side / 2.0), w - side / 2.0)
    cy = min(max(c[1], side / 2.0), h - side / 2.0)
    return float(cx), float(cy)


def plan_video(rng: np.random.Generator, coco: CocoIndex, pool: list[int], used: set[int], frames: int,
               shot_range: tuple[int, int]) -> list[dict]:
    """Sample shots, shot lengths, images and camera moves for one video."""
    n_shots = int(rng.integers(shot_range[0], shot_range[1] + 1))
    lengths = rng.multinomial(frames - n_shots, np.full(n_shots, 1.0 / n_shots)) + 1
    available = [iid for iid in pool if iid not in used]
    if len(available) < n_shots:
        raise RuntimeError("image pool exhausted")
    picks = [int(available[i]) for i in rng.choice(len(available), size=n_shots, replace=False)]
    if n_shots >= 3 and rng.random() < REVISIT_PROB:
        j = int(rng.integers(2, n_shots))
        i = int(rng.integers(0, j - 1))
        picks[j] = picks[i]
    used.update(picks)

    shots = []
    start = 0
    for s in range(n_shots):
        im = coco.images[picks[s]]
        w, h = float(im["width"]), float(im["height"])
        m = min(w, h)
        motion = str(rng.choice(MOTION_TYPES, p=MOTION_PROBS))
        side0 = float(rng.uniform(0.55, 1.0) * m)
        c0 = _valid_center(rng, side0, w, h)
        if motion == "static":
            side1, c1 = side0, c0
        elif motion == "slow":
            side1 = float(np.clip(side0 * rng.uniform(0.85, 1.15), 0.5 * m, m))
            shift = rng.uniform(-0.12, 0.12, size=2) * m
            c1 = _clip_center((c0[0] + shift[0], c0[1] + shift[1]), side1, w, h)
        else:
            side1 = float(rng.uniform(0.55, 1.0) * m)
            c1 = _valid_center(rng, side1, w, h)
        shots.append(
            {
                "image_id": picks[s],
                "start": int(start),
                "length": int(lengths[s]),
                "motion": motion,
                "box0": (c0[0], c0[1], side0),
                "box1": (c1[0], c1[1], side1),
            }
        )
        start += int(lengths[s])
    assert start == frames
    return shots


def frame_boxes(shot: dict) -> list[tuple[float, float, float, float]]:
    """Linearly interpolated square crop boxes (x0, y0, x1, y1) for a shot."""
    out = []
    n = shot["length"]
    for i in range(n):
        t = i / (n - 1) if n > 1 else 0.0
        cx = (1 - t) * shot["box0"][0] + t * shot["box1"][0]
        cy = (1 - t) * shot["box0"][1] + t * shot["box1"][1]
        side = (1 - t) * shot["box0"][2] + t * shot["box1"][2]
        out.append((cx - side / 2.0, cy - side / 2.0, cx + side / 2.0, cy + side / 2.0))
    return out


# --------------------------------------------------------------------------
# Rendering and labels
# --------------------------------------------------------------------------


def render_frame(image: Image.Image, box: tuple[float, float, float, float]) -> np.ndarray:
    frame = image.resize((IMAGE_SIZE, IMAGE_SIZE), resample=Image.Resampling.BICUBIC, box=box)
    return np.asarray(frame, dtype=np.uint8)


def instance_coverage(ann: dict, box: tuple[float, float, float, float]) -> np.ndarray | None:
    """Fraction of every 16x16 token cell covered by the instance polygons."""
    x0, y0, x1, y1 = box
    bx, by, bw, bh = ann["bbox"]
    if bx > x1 or by > y1 or bx + bw < x0 or by + bh < y0:
        return None
    scale = IMAGE_SIZE / (x1 - x0)
    canvas = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
    draw = ImageDraw.Draw(canvas)
    for poly in ann["polys"]:
        pts = (poly - np.array([x0, y0])) * scale
        draw.polygon([tuple(p) for p in pts.tolist()], fill=1)
    mask = np.asarray(canvas, dtype=np.float32)
    if not mask.any():
        return None
    return mask.reshape(GRID, PATCH, GRID, PATCH).mean(axis=(1, 3)).reshape(-1)


def frame_token_labels(anns: list[dict], box, local_ids: dict[int, int], categories: dict[int, int]) -> np.ndarray:
    """Video-local instance id (0 = no instance) for every token of one frame."""
    best_cov = np.zeros(TOKENS_PER_FRAME, dtype=np.float32)
    labels = np.zeros(TOKENS_PER_FRAME, dtype=np.int16)
    for ann in anns:
        cov = instance_coverage(ann, box)
        if cov is None:
            continue
        better = (cov >= COVER_MIN) & (cov > best_cov)
        if not better.any():
            continue
        if ann["id"] not in local_ids:
            local_ids[ann["id"]] = len(local_ids) + 1
            categories[local_ids[ann["id"]]] = ann["category_id"]
        labels[better] = local_ids[ann["id"]]
        best_cov[better] = cov[better]
    return labels


# --------------------------------------------------------------------------
# Encoder
# --------------------------------------------------------------------------


class SiglipEncoder:
    """SigLIP-B/16-224 vision tower: penultimate tokens, head attention, head output."""

    def __init__(self, model_dir: Path = SIGLIP_DIR, device: str | None = None):
        import torch
        from transformers import SiglipVisionModel

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = SiglipVisionModel.from_pretrained(str(model_dir), torch_dtype=torch.float32)
        self.model = model.to(self.device).eval()

    def encode(self, frames: np.ndarray, batch: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        torch = self.torch
        toks, sals, globs = [], [], []
        vm = self.model.vision_model
        head = vm.head
        for i in range(0, len(frames), batch):
            x = torch.from_numpy(np.ascontiguousarray(frames[i:i + batch])).to(self.device)
            x = x.permute(0, 3, 1, 2).float().div(255.0).sub(0.5).div(0.5)
            with torch.no_grad():
                out = vm(pixel_values=x, output_hidden_states=True)
                pen = out.hidden_states[-2]                     # penultimate layer, [B, 196, 768]
                h = vm.post_layernorm(pen)
                probe = head.probe.repeat(h.shape[0], 1, 1)
                attn_out, attn_w = head.attention(probe, h, h, need_weights=True, average_attn_weights=True)
                pooled = attn_out + head.mlp(head.layernorm(attn_out))
            toks.append(pen.float().cpu().numpy().astype(np.float16))
            sals.append(attn_w[:, 0, :].float().cpu().numpy().astype(np.float32))
            globs.append(pooled[:, 0, :].float().cpu().numpy().astype(np.float32))
        return np.concatenate(toks), np.concatenate(sals), np.concatenate(globs)


# --------------------------------------------------------------------------
# Split builder
# --------------------------------------------------------------------------


def build_split(coco: CocoIndex, encoder: SiglipEncoder, rng: np.random.Generator, pool: list[int], used: set[int],
                n_videos: int, frames: int, shot_range: tuple[int, int], video_ids: list[int]) -> tuple[dict, dict]:
    """Return (inputs, labels) dictionaries of numpy arrays for one split."""
    tok_all, sal_all, glob_all = [], [], []
    inst_all, shot_all, cat_rows, img_rows, motion_rows = [], [], [], [], []
    for v in range(n_videos):
        shots = plan_video(rng, coco, pool, used, frames, shot_range)
        frames_rgb = np.zeros((frames, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        inst = np.zeros((frames, TOKENS_PER_FRAME), dtype=np.int16)
        frame_shot = np.zeros(frames, dtype=np.int16)
        local_ids: dict[int, int] = {}
        categories: dict[int, int] = {}
        for s_idx, shot in enumerate(shots):
            image = coco.load_image(shot["image_id"])
            anns = coco.anns.get(shot["image_id"], [])
            for k, box in enumerate(frame_boxes(shot)):
                f = shot["start"] + k
                frames_rgb[f] = render_frame(image, box)
                inst[f] = frame_token_labels(anns, box, local_ids, categories)
                frame_shot[f] = s_idx
        tok, sal, glob = encoder.encode(frames_rgb)
        tok_all.append(tok)
        sal_all.append(sal)
        glob_all.append(glob)
        inst_all.append(inst)
        shot_all.append(frame_shot)
        cat_rows.append([categories[i] for i in range(1, len(categories) + 1)])
        img_rows.append([s["image_id"] for s in shots])
        motion_rows.append([MOTION_TYPES.index(s["motion"]) for s in shots])
        print(f"  video {v + 1}/{n_videos}: {len(shots)} shots, {len(categories)} labelled instances", flush=True)

    def _pad(rows: list[list[int]]) -> np.ndarray:
        width = max(1, max(len(r) for r in rows))
        out = np.full((len(rows), width), -1, dtype=np.int64)
        for i, r in enumerate(rows):
            out[i, : len(r)] = r
        return out

    inputs = {
        "token_features": np.stack(tok_all).astype(np.float16),
        "frame_features": np.stack(glob_all).astype(np.float32),
        "salience": np.stack(sal_all).astype(np.float32),
        "video_ids": np.asarray(video_ids, dtype=np.int64),
        "grid_hw": np.asarray([GRID, GRID], dtype=np.int64),
    }
    labels = {
        "video_ids": np.asarray(video_ids, dtype=np.int64),
        "token_instance": np.stack(inst_all).astype(np.int16),
        "frame_shot": np.stack(shot_all).astype(np.int16),
        "instance_category": _pad(cat_rows),
        "shot_image_id": _pad(img_rows),
        "shot_motion": _pad(motion_rows),
    }
    return inputs, labels


def npz_bytes(arrays: dict) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()
