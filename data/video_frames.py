"""Uniform frame sampling for the benchmark videos (train split).

Mirrors lmms-eval's LLaVA-OneVision loader: ``np.linspace(0, n_frames - 1, 32)``
frame indices (restricted to the [start, end] bound for the MVBench tasks whose
official protocol uses one), each frame resized to 384 x 384 with bicubic
resampling (the SigLIP preprocessing of LLaVA-OneVision).  MVBench's TVQA task
ships 3-fps JPEG frame folders instead of videos.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 384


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


def sample_frames(video: dict, root: Path, n: int = 32) -> np.ndarray:
    """(n, 384, 384, 3) uint8 frames of one benchmark video entry."""
    path = root / video["bench"] / video["file"]
    if video["kind"] == "frames":
        return _frames_folder(path, n, video.get("start"), video.get("end"), video.get("fps"))
    return _video(path, n, video.get("start"), video.get("end"))
