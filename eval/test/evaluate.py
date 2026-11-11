"""Hidden held-out evaluator for the video-token pruning gym.

Usage (no arguments scores every method registered under ``outputs/*.json``):

    python eval/test/evaluate.py [--outputs outputs/a.json ...] [--scores scoring/scores_test.json]

A *method* is a manifest ``outputs/<name>.json`` with a ``command`` containing the
placeholders ``{input}`` and ``{output}``.  The held-out inputs of every
experiment are stored encrypted in shards of 24 videos.  For every shard this
evaluator decrypts the inputs into a private temporary directory, runs the
command once on that shard, reads the raw output JSON, validates it and
recomputes every scored number itself from the raw positions and merge weights,
the original token features and the hidden object-instance labels (also
encrypted at rest).  Nothing the method writes besides positions and merge
weights is read.  Metrics are aggregated over all shards of an experiment.

The token budget of an experiment is fixed here: ``frames * floor(196 * r)``
tokens per video (608 of 6272 for 32 frames, 1216 of 12544 for 64 frames at
r = 10%, the paper's 9.7% operating point).

Any failure (missing manifest fields, non-zero exit, timeout, unreadable or
invalid output, a missing video, a duplicate or out-of-range position, a
non-finite / negative / non-normalised merge weight, more retained tokens than
the experiment's budget) on any shard scores that method as failed: it receives
the worst value of every metric of that experiment.  If no method is registered, a
``missing_method`` entry with worst values is written.  This file shares no
code with ``eval/train/``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent / "assets"
DOWNLOADS = ROOT / "data" / "downloads"

EXPERIMENTS = {
    # name: frames per video, retention ratio, number of 24-video shards; the token budget is fixed here.
    "video_token_pruning_r10": {"frames": 32, "retention": 0.10, "shards": 4},
    "long_video_pruning_r10": {"frames": 64, "retention": 0.10, "shards": 4},
}
TOKENS_PER_FRAME = 196
MASS_MIN = 0.5            # share of a retained token's merge weight that must come from the object it sits on
WEIGHT_TOL = 1e-3
METHOD_TIMEOUT = 3600
FINGERPRINT_TOL = 2e-2
SCORE_WEIGHTS = {"frame": 1.0 / 3.0, "shot": 1.0 / 3.0, "fidelity": 1.0 / 3.0}
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,79}$")

TEST_KEY = 198771582088078674049703940191352292140
FINGERPRINT_DIMS = 8
CHUNK = 1 << 24


def budget_tokens(exp: str) -> int:
    spec = EXPERIMENTS[exp]
    return spec["frames"] * int(spec["retention"] * TOKENS_PER_FRAME)


def worst_metrics(exp: str) -> dict:
    total = EXPERIMENTS[exp]["frames"] * TOKENS_PER_FRAME
    return {
        "video_understanding_score": 0.0,
        "frame_object_recall": 0.0,
        "shot_object_recall": 0.0,
        "object_feature_fidelity": 0.0,
        "context_reconstruction": 0.0,
        "retained_token_ratio": 100.0,
        "avg_retained_tokens": float(total),
    }


# --------------------------------------------------------------------------
# Hidden inputs
# --------------------------------------------------------------------------


def _keystream(n: int, tag: str, chunk: int) -> np.ndarray:
    tag_int = int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "little")
    seed = [TEST_KEY & ((1 << 64) - 1), TEST_KEY >> 64, tag_int, chunk]
    return np.frombuffer(np.random.Generator(np.random.PCG64(seed)).bytes(n), dtype=np.uint8)


def _decrypt_file(src: Path, tag: str, dst: Path | None = None) -> bytes | None:
    """Stream-decrypt ``src``; write to ``dst`` or return the plaintext bytes."""
    out = io.BytesIO() if dst is None else dst.open("wb")
    try:
        with src.open("rb") as fh:
            c = 0
            while True:
                block = fh.read(CHUNK)
                if not block:
                    break
                arr = np.frombuffer(block, dtype=np.uint8)
                out.write(np.bitwise_xor(arr, _keystream(len(arr), tag, c)).tobytes())
                c += 1
        return out.getvalue() if dst is None else None
    finally:
        if dst is not None:
            out.close()


def _shard_path(exp: str, shard: int) -> Path:
    return DOWNLOADS / f"{exp}_test_inputs_{shard}.enc"


def _ensure_inputs() -> None:
    missing = [e for e in EXPERIMENTS for s in range(EXPERIMENTS[e]["shards"]) if not _shard_path(e, s).exists()]
    if missing:
        print(f"held-out inputs missing for {sorted(set(missing))}; rebuilding them", flush=True)
        subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "build_test_set.py"), "--inputs-only"],
                       cwd=ROOT, check=True)


def _check_fingerprint(exp: str, shard: int, arrays: dict) -> None:
    with np.load(ASSETS / f"{exp}_fingerprint.npz") as z:
        ref = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"{shard}/")}
    if not ref:
        raise ValueError(f"{exp}: no fingerprint for shard {shard}")
    tok = arrays["token_features"]
    if tuple(tok.shape) != tuple(int(x) for x in ref["shape"]):
        raise ValueError(f"{exp}: held-out token array has shape {tok.shape}, expected {tuple(ref['shape'])}")
    if not np.array_equal(arrays["video_ids"], ref["video_ids"]):
        raise ValueError(f"{exp}: held-out video ids do not match")
    rng = np.random.default_rng(TEST_KEY & 0xFFFFFFFF)
    dim = tok.shape[-1]
    proj = rng.standard_normal((dim, FINGERPRINT_DIMS)).astype(np.float32) / np.sqrt(dim)
    gdim = arrays["frame_features"].shape[-1]
    gproj = rng.standard_normal((gdim, FINGERPRINT_DIMS)).astype(np.float32) / np.sqrt(gdim)
    checks = {
        "token_mean_proj": tok.mean(axis=2, dtype=np.float32) @ proj,
        "frame_feature_proj": arrays["frame_features"].astype(np.float32) @ gproj,
        "salience_max": arrays["salience"].astype(np.float32).max(axis=2),
    }
    for key, value in checks.items():
        diff = np.abs(value - ref[key])
        if not np.all(np.isfinite(value)) or float(diff.max()) > FINGERPRINT_TOL * (1.0 + float(np.abs(ref[key]).max())):
            raise ValueError(f"{exp}: held-out inputs failed the integrity check ({key})")


def load_labels(exp: str) -> dict:
    """Decrypt the hidden object-instance labels of one experiment (in memory)."""
    plain = _decrypt_file(ASSETS / f"{exp}_labels.enc", f"{exp}/labels")
    with np.load(io.BytesIO(plain), allow_pickle=False) as z:
        labels = {k: z[k] for k in ("video_ids", "token_instance", "frame_shot")}
    labels["row"] = {int(v): i for i, v in enumerate(labels["video_ids"])}
    return labels


def load_shard(exp: str, shard: int, workdir: Path) -> tuple[Path, dict]:
    """Decrypt the held-out inputs of one shard into ``workdir``."""
    path = workdir / f"{exp}_inputs_{shard}.npz"
    _decrypt_file(_shard_path(exp, shard), f"{exp}/inputs/{shard}", path)
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in ("token_features", "frame_features", "salience", "video_ids")}
    _check_fingerprint(exp, shard, arrays)
    return path, arrays


# --------------------------------------------------------------------------
# Methods
# --------------------------------------------------------------------------


def discover(paths: list[Path]) -> list[dict]:
    methods, used = [], set()
    for path in paths:
        entry = {"path": str(path), "manifest": None, "error": None}
        stem = re.sub(r"[^A-Za-z0-9_.\-]", "_", path.stem).lstrip("_.-") or "method"
        name = stem
        try:
            manifest = json.loads(path.read_text())
            if not isinstance(manifest, dict):
                raise ValueError("manifest must be a JSON object")
            cand = manifest.get("method")
            if isinstance(cand, str):
                cand = cand.strip().lstrip("_.-")
                if NAME_RE.match(cand):
                    name = cand
            command = manifest.get("command")
            if not isinstance(command, str) or "{input}" not in command or "{output}" not in command:
                raise ValueError("manifest needs a 'command' string with {input} and {output} placeholders")
            entry["manifest"] = manifest
        except Exception as exc:  # noqa: BLE001 - any manifest problem fails the method
            entry["error"] = f"invalid manifest: {exc}"
        base, k = name, 2
        while name in used:
            name = f"{base}__{k}"
            k += 1
        used.add(name)
        entry["name"] = name
        methods.append(entry)
    return methods


def run_method(entry: dict, exp: str, shard: int, input_path: Path, workdir: Path) -> tuple[Path | None, str | None]:
    out_path = workdir / f"{entry['name']}__{exp}__{shard}.json"
    log_path = workdir / f"{entry['name']}__{exp}__{shard}.log"
    command = (entry["manifest"]["command"]
               .replace("{input}", shlex.quote(str(input_path)))
               .replace("{output}", shlex.quote(str(out_path)))
               .replace("{experiment}", shlex.quote(exp)))
    try:
        with log_path.open("w") as log:
            proc = subprocess.run(["bash", "-c", command], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=METHOD_TIMEOUT)
    except subprocess.TimeoutExpired:
        return None, f"timed out after {METHOD_TIMEOUT}s"
    if proc.returncode != 0:
        tail = log_path.read_text(errors="replace")[-600:]
        return None, f"command exited with {proc.returncode}: {tail}"
    if not out_path.exists():
        return None, "command produced no output file"
    return out_path, None


# --------------------------------------------------------------------------
# Output validation and scoring
# --------------------------------------------------------------------------


def _int_array(values, what: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1 or arr.size == 0 or arr.dtype.kind not in "iu":
        raise ValueError(f"{what} must be a non-empty list of integers")
    return arr.astype(np.int64)


def parse_output(obj, video_ids: np.ndarray, frames: int, budget: int) -> dict:
    if not isinstance(obj, dict) or not isinstance(obj.get("videos"), list):
        raise ValueError("output must be an object with a 'videos' list")
    by_id = {}
    for video in obj["videos"]:
        if not isinstance(video, dict):
            raise ValueError("every video entry must be an object")
        vid = video.get("video_id")
        if not isinstance(vid, int) or isinstance(vid, bool):
            raise ValueError("video_id must be an integer")
        if vid in by_id:
            raise ValueError(f"duplicate video_id {vid}")
        by_id[vid] = video
    total = frames * TOKENS_PER_FRAME
    parsed = {}
    for vid in (int(v) for v in video_ids):
        if vid not in by_id:
            raise ValueError(f"missing video_id {vid}")
        video = by_id[vid]
        pos = _int_array(video.get("positions"), f"video {vid} positions")
        if len(pos) > budget:
            raise ValueError(f"video {vid} retains {len(pos)} tokens, budget is {budget}")
        if pos.min() < 0 or pos.max() >= total:
            raise ValueError(f"video {vid} has a position outside [0, {total})")
        if len(np.unique(pos)) != len(pos):
            raise ValueError(f"video {vid} has duplicate positions")
        sources = video.get("sources")
        if sources is None:
            sources = [None] * len(pos)
        if not isinstance(sources, list) or len(sources) != len(pos):
            raise ValueError(f"video {vid} sources must align with positions")
        out_src = []
        for src in sources:
            if src is None:
                out_src.append(None)
                continue
            if not isinstance(src, list) or len(src) != 2:
                raise ValueError(f"video {vid}: a source entry must be [indices, weights]")
            idx = _int_array(src[0], f"video {vid} source indices")
            w = np.asarray(src[1], dtype=np.float64)
            if w.shape != idx.shape:
                raise ValueError(f"video {vid}: source weights must align with source indices")
            if idx.min() < 0 or idx.max() >= total:
                raise ValueError(f"video {vid}: source index out of range")
            if not np.all(np.isfinite(w)) or np.any(w < 0) or abs(float(w.sum()) - 1.0) > WEIGHT_TOL:
                raise ValueError(f"video {vid}: merge weights must be finite, non-negative and sum to 1")
            out_src.append((idx, w / w.sum()))
        parsed[vid] = (pos, out_src)
    return parsed


def score_video(tokens: np.ndarray, inst: np.ndarray, shot: np.ndarray, pos: np.ndarray, sources: list) -> dict:
    frames, n_tok, dim = tokens.shape
    x = tokens.reshape(frames * n_tok, dim).astype(np.float32)
    lab = inst.reshape(-1).astype(np.int64)
    merged = np.empty((len(pos), dim), dtype=np.float32)
    pos_lab = lab[pos]
    hits = set()
    for r, (p, src) in enumerate(zip(pos, sources)):
        if src is None:
            merged[r] = x[p]
            mass = 1.0
        else:
            idx, w = src
            merged[r] = (w[:, None] * x[idx]).sum(axis=0)
            mass = float(w[lab[idx] == pos_lab[r]].sum())
        if pos_lab[r] > 0 and mass >= MASS_MIN - 1e-9:
            hits.add((int(pos_lab[r]), int(p) // n_tok))

    xn = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
    mn = merged / np.maximum(np.linalg.norm(merged, axis=1, keepdims=True), 1e-6)
    ret_frame = pos // n_tok

    frame_fracs, shot_hits, fidelity = [], [], []
    for s in np.unique(shot):
        shot_frames = np.nonzero(shot == s)[0]
        present: dict[int, list[int]] = {}
        for f in shot_frames:
            for k in np.unique(inst[f]):
                if k > 0:
                    present.setdefault(int(k), []).append(int(f))
        if not present:
            continue
        in_shot = np.isin(ret_frame, shot_frames)
        shot_tok = (shot_frames[:, None] * n_tok + np.arange(n_tok)[None, :]).reshape(-1)
        shot_lab = lab[shot_tok]
        for k, fs in present.items():
            n_hit = sum(1 for f in fs if (k, f) in hits)
            frame_fracs.append(n_hit / len(fs))
            shot_hits.append(1.0 if n_hit else 0.0)
            if in_shot.any():
                mu = x[shot_tok[shot_lab == k]].mean(axis=0)
                mu = mu / max(float(np.linalg.norm(mu)), 1e-6)
                fidelity.append(max(0.0, float((mn[in_shot] @ mu).max())))
            else:
                fidelity.append(0.0)

    sims = xn @ mn.T
    tok_shot = np.repeat(shot.astype(np.int64), n_tok)
    ret_shot = shot.astype(np.int64)[pos // n_tok]
    sims[tok_shot[:, None] != ret_shot[None, :]] = -np.inf
    best = sims.max(axis=1)
    best = np.where(np.isfinite(best), np.maximum(best, 0.0), 0.0)
    return {
        "frame_sum": float(np.sum(frame_fracs)),
        "shot_sum": float(np.sum(shot_hits)),
        "fidelity_sum": float(np.sum(fidelity)),
        "pairs": len(frame_fracs),
        "recon": float(best.mean()),
        "retained": int(len(pos)),
        "total": int(frames * n_tok),
    }


def aggregate(per_video: list[dict]) -> dict:
    pairs = max(1, sum(v["pairs"] for v in per_video))
    frame = 100.0 * sum(v["frame_sum"] for v in per_video) / pairs
    shot = 100.0 * sum(v["shot_sum"] for v in per_video) / pairs
    fidelity = sum(v["fidelity_sum"] for v in per_video) / pairs
    recon = float(np.mean([v["recon"] for v in per_video]))
    ratio = 100.0 * float(np.mean([v["retained"] / v["total"] for v in per_video]))
    return {
        "video_understanding_score": SCORE_WEIGHTS["frame"] * frame + SCORE_WEIGHTS["shot"] * shot
        + SCORE_WEIGHTS["fidelity"] * 100.0 * fidelity,
        "frame_object_recall": frame,
        "shot_object_recall": shot,
        "object_feature_fidelity": fidelity,
        "context_reconstruction": recon,
        "retained_token_ratio": ratio,
        "avg_retained_tokens": float(np.mean([v["retained"] for v in per_video])),
    }


def score_shard(exp: str, out_path: Path, arrays: dict, labels: dict) -> list[dict]:
    obj = json.loads(out_path.read_text())
    frames = EXPERIMENTS[exp]["frames"]
    parsed = parse_output(obj, arrays["video_ids"], frames, budget_tokens(exp))
    per_video = []
    for i, vid in enumerate(arrays["video_ids"]):
        pos, src = parsed[int(vid)]
        row = labels["row"][int(vid)]
        stats = score_video(arrays["token_features"][i], labels["token_instance"][row], labels["frame_shot"][row], pos, src)
        stats["video_id"] = int(vid)
        per_video.append(stats)
    return per_video


def finalize(per_video: list[dict]) -> dict:
    metrics = aggregate(per_video)
    for key, value in metrics.items():
        if not np.isfinite(value):
            raise ValueError(f"non-finite metric {key}")
    return metrics


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", type=Path, nargs="*", default=None,
                        help="method manifests (default: every outputs/*.json)")
    parser.add_argument("--scores", type=Path, default=ROOT / "scoring" / "scores_test.json")
    parser.add_argument("--per-video", type=Path, default=None, help="optional per-video diagnostics file")
    args = parser.parse_args()

    if args.scores.exists():
        args.scores.unlink()
    paths = args.outputs if args.outputs else sorted((ROOT / "outputs").glob("*.json"))
    methods = discover([Path(p) for p in paths])
    results = {exp: {} for exp in EXPERIMENTS}
    status: dict[str, dict] = {}
    per_video_all: dict = {}
    started = time.time()

    workdir = Path(tempfile.mkdtemp(prefix="heldout_", dir=str(ROOT / "tmp") if (ROOT / "tmp").is_dir() else None))
    try:
        data_error: dict[str, str] = {}
        try:
            _ensure_inputs()
        except Exception as exc:  # noqa: BLE001
            for exp in EXPERIMENTS:
                data_error[exp] = f"held-out inputs unavailable: {exc}"
        for entry in methods:
            status[entry["name"]] = {"manifest": entry["path"]}

        # One experiment and one shard at a time: decrypt, run every method, score, discard.
        for exp in EXPERIMENTS:
            state = {e["name"]: {"reason": e["error"], "per_video": []} for e in methods}
            labels = None
            if exp not in data_error:
                try:
                    labels = load_labels(exp)
                except Exception as exc:  # noqa: BLE001
                    data_error[exp] = f"held-out label error: {exc}"
            for shard in range(EXPERIMENTS[exp]["shards"]):
                if exp in data_error:
                    break
                try:
                    input_path, arrays = load_shard(exp, shard, workdir)
                    if any(int(v) not in labels["row"] for v in arrays["video_ids"]):
                        raise ValueError("labels missing for some held-out videos")
                except Exception as exc:  # noqa: BLE001
                    data_error[exp] = f"held-out data error (shard {shard}): {exc}"
                    break
                for entry in methods:
                    st = state[entry["name"]]
                    if st["reason"] is not None:
                        continue
                    out_path, reason = run_method(entry, exp, shard, input_path, workdir)
                    if reason is None:
                        try:
                            st["per_video"].extend(score_shard(exp, out_path, arrays, labels))
                        except Exception as exc:  # noqa: BLE001
                            reason = f"invalid output: {exc}"
                        finally:
                            out_path.unlink(missing_ok=True)
                    if reason is not None:
                        st["reason"] = f"shard {shard}: {reason}"
                input_path.unlink(missing_ok=True)
                del arrays
            for entry in methods:
                name = entry["name"]
                st = state[name]
                reason = data_error.get(exp) or st["reason"]
                metrics = None
                if reason is None:
                    try:
                        metrics = finalize(st["per_video"])
                        per_video_all.setdefault(name, {})[exp] = st["per_video"]
                    except Exception as exc:  # noqa: BLE001
                        reason = f"invalid output: {exc}"
                if metrics is None:
                    metrics = worst_metrics(exp)
                    status[name][exp] = f"failed: {reason}"
                    print(f"[{exp}] {name}: FAILED ({reason})", flush=True)
                else:
                    status[name][exp] = "ok"
                    print(f"[{exp}] {name}: score {metrics['video_understanding_score']:.3f}", flush=True)
                results[exp][name] = metrics
        if not methods:
            for exp in EXPERIMENTS:
                results[exp]["missing_method"] = worst_metrics(exp)
            status["missing_method"] = {exp: "failed: no method manifest under outputs/" for exp in EXPERIMENTS}
    except Exception:  # noqa: BLE001 - never leave without a score file
        traceback.print_exc()
        for entry in methods or [{"name": "missing_method"}]:
            for exp in EXPERIMENTS:
                results[exp].setdefault(entry["name"], worst_metrics(exp))
                status.setdefault(entry["name"], {}).setdefault(exp, "failed: evaluator error")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    scores = {
        "_metadata": {
            "slice": "test",
            "budgets": {exp: budget_tokens(exp) for exp in EXPERIMENTS},
            "status": status,
            "elapsed_seconds": round(time.time() - started, 1),
        },
        "experiments": {exp: {"results": results[exp]} for exp in EXPERIMENTS},
    }
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(scores, indent=2) + "\n")
    if args.per_video is not None:
        args.per_video.parent.mkdir(parents=True, exist_ok=True)
        args.per_video.write_text(json.dumps(per_video_all))
    print(args.scores)


if __name__ == "__main__":
    main()
