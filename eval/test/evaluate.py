"""Hidden held-out evaluator: video-token pruning scored by LLaVA-OneVision-7B video QA.

Usage (no arguments scores every method registered under ``outputs/*.json``):

    python eval/test/evaluate.py [--outputs outputs/a.json ...] [--scores scoring/scores_test.json]

A *method* is a manifest ``outputs/<name>.json`` whose ``command`` contains the
placeholders ``{input}`` and ``{output}``.  The held-out videos are stored as
encrypted frame shards (``eval/test/cache/``, built by ``build_test_set.py``).
For every shard this evaluator

1. decrypts the frames in memory and checks them against the stored fingerprint;
2. encodes them with the frozen LLaVA-OneVision-7B vision tower, projector and
   pooling (196 tokens per frame) and the pretrained SigLIP head (per-token
   [CLS]-probe attention and a global feature per frame);
3. writes the method input directory ``{input}`` (``features.npz`` and
   ``task.json`` with the experiment's retention ratio and token budget) and runs
   the method command once per experiment;
4. reads the raw output ``{output}`` (an ``.npz`` with retained positions and
   convex merge weights over the original tokens), validates it, rebuilds every
   retained token itself from the original tokens and the merge weights, places it
   at its original position (RoPE position ids of the full sequence, as FastVID
   does) and asks LLaVA-OneVision-7B each held-out multiple-choice question about
   the video.  The predicted answer is the option letter with the highest logit
   after the benchmark's answer prefix.

The questions and answers are decrypted only in this process's memory; nothing a
method writes besides positions and merge weights is read.  The token budget per
video is fixed here: ``32 * floor(196 * r)`` = 608 (r = 10%) and 288 (r = 5%).
Any failure (invalid manifest, non-zero exit, timeout, missing/invalid output,
missing video, duplicate or out-of-range position, more tokens than the budget,
a retained token without sources, non-finite / negative / unnormalised weights)
on any shard scores that method as failed: the worst value of every metric of
that experiment.  A data or model integrity error gives every method worst
values.  If no method is registered, ``missing_method`` gets worst values.
This file shares no code with ``eval/train/``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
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

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS (set before CUDA starts)

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
CACHE = HERE / "cache"
MODEL_DIR = ROOT / "data" / "downloads" / "llava-onevision-qwen2-7b-ov-hf"
SIGLIP_DIR = ROOT / "data" / "downloads" / "siglip-so400m-patch14-384"

EXPERIMENTS = {
    # name: retention ratio r; every method keeps at most 32 * floor(196 * r) tokens per video
    "videoqa_r10": {"retention": 0.10},
    "videoqa_r5": {"retention": 0.05},
}
FRAMES = 32
TOKENS_PER_FRAME = 196
TOTAL_TOKENS = FRAMES * TOKENS_PER_FRAME
BENCHES = ("videomme", "mvbench", "mlvu")
WEIGHT_TOL = 1e-3
METHOD_TIMEOUT = 3600
FINGERPRINT_TOL = 3.0
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,79}$")
TEST_KEY = 0x5F3A1C9E77B2D4086E1F2A3B4C5D6E7F
CHUNK = 1 << 24
SYSTEM_PREFIX = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
USER_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"

MODEL_SHA256 = {
    "llava-onevision-qwen2-7b-ov-hf/model-00001-of-00004.safetensors": "ad4cb27d2a3f6e987147619cf2508a5bbb1b6b4c2d5533501fcc4a287a90e5af",
    "llava-onevision-qwen2-7b-ov-hf/model-00002-of-00004.safetensors": "cfaed9e4ba187283a936fd6df5d55148a6de5a8416f1279778b364232c05f39a",
    "llava-onevision-qwen2-7b-ov-hf/model-00003-of-00004.safetensors": "86cb0bb7f7d57873b27f16fd66b54be71055e582a48ce26e30884bfb209dffd4",
    "llava-onevision-qwen2-7b-ov-hf/model-00004-of-00004.safetensors": "a2d1e40e47e9b524efcbbcab68e97fe4e7aadfe9a51bc14b54cc2331c48ebff6",
    "llava-onevision-qwen2-7b-ov-hf/config.json": "69277c2c9ba8a4f61d2e72f79fbe02e043b8c3af670858a606818527f971a0c2",
    "llava-onevision-qwen2-7b-ov-hf/tokenizer.json": "3c0ce3213b50ff38d8aa1e91136a2d2cb142a3f569246170872e439cb2a29d15",
    "llava-onevision-qwen2-7b-ov-hf/model.safetensors.index.json": "e389b969d3b9b7120f136fbf6592cbbc1c07326157cae6f863fb64559261dae9",
    "siglip-so400m-patch14-384/model.safetensors": "ea2abad2b7f8a9c1aa5e49a244d5d57ffa71c56f720c94bc5d240ef4d6e1d94a",
    "siglip-so400m-patch14-384/config.json": "adc04928d8fd19a61822584fe0cf2e813e5ebac17f3e49fb1ea096860ae6457b",
}


def budget_tokens(exp: str) -> int:
    return FRAMES * int(TOKENS_PER_FRAME * EXPERIMENTS[exp]["retention"])


def worst_metrics(exp: str) -> dict:
    out = {"avg_accuracy": 0.0}
    out.update({f"{b}_accuracy": 0.0 for b in BENCHES})
    out.update({"correct_option_probability": 0.0, "retained_token_ratio": 100.0,
                "avg_retained_tokens": float(TOTAL_TOKENS)})
    return out


# --------------------------------------------------------------------------
# Hidden data
# --------------------------------------------------------------------------


def _keystream(n: int, tag: str, chunk: int | None = None) -> np.ndarray:
    tag_int = int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "little")
    seed = [TEST_KEY & ((1 << 64) - 1), TEST_KEY >> 64, tag_int] + ([] if chunk is None else [chunk])
    return np.frombuffer(np.random.Generator(np.random.PCG64(seed)).bytes(n), dtype=np.uint8)


def _decrypt_stream(src: Path, tag: str) -> bytes:
    out = io.BytesIO()
    with src.open("rb") as fh:
        c = 0
        while True:
            block = fh.read(CHUNK)
            if not block:
                break
            arr = np.frombuffer(block, dtype=np.uint8)
            out.write(np.bitwise_xor(arr, _keystream(len(arr), tag, c)).tobytes())
            c += 1
    return out.getvalue()


def load_questions() -> dict[str, list[dict]]:
    """Held-out questions and answers, decrypted in memory, grouped by video key."""
    raw = (ASSETS / "test_questions.enc").read_bytes()
    plain = np.bitwise_xor(np.frombuffer(raw, dtype=np.uint8), _keystream(len(raw), "test/questions")).tobytes()
    by_video: dict[str, list[dict]] = {}
    for q in json.loads(plain.decode()):
        by_video.setdefault(q["video_key"], []).append(q)
    return by_video


def load_frame_shard(shard: int, expected_keys: list[str], fingerprints: dict) -> tuple[list[str], np.ndarray]:
    plain = _decrypt_stream(CACHE / f"test_frames_{shard:03d}.enc", f"test/frames/{shard}")
    with np.load(io.BytesIO(plain), allow_pickle=False) as z:
        frames, keys = z["frames"], [str(k) for k in z["keys"]]
    if keys != expected_keys:
        raise ValueError(f"frame shard {shard}: video keys do not match the manifest")
    if frames.shape[1:] != (FRAMES, 384, 384, 3) or frames.dtype != np.uint8:
        raise ValueError(f"frame shard {shard}: unexpected frame array {frames.shape} {frames.dtype}")
    for i, k in enumerate(keys):
        fp = frames[i].reshape(FRAMES, -1, 3).mean(axis=1)
        if k not in fingerprints or float(np.abs(fp - fingerprints[k]).max()) > FINGERPRINT_TOL:
            raise ValueError(f"frame shard {shard}: video {k} failed the integrity check")
    return keys, frames


def check_models() -> None:
    for rel, digest in MODEL_SHA256.items():
        h = hashlib.sha256()
        with (ROOT / "data" / "downloads" / rel).open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 24), b""):
                h.update(block)
        if h.hexdigest() != digest:
            raise ValueError(f"model file {rel} does not match its pinned sha256")


# --------------------------------------------------------------------------
# LLaVA-OneVision-7B: video encoding and multiple-choice scoring
# --------------------------------------------------------------------------


class VideoQAModel:
    def __init__(self, device: str = "cuda"):
        import torch
        from transformers import AutoTokenizer, LlavaOnevisionForConditionalGeneration, SiglipVisionModel

        self.torch, self.device, self.dtype = torch, device, torch.float16
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
        kwargs = {"torch_dtype": self.dtype, "low_cpu_mem_usage": True, "attn_implementation": "sdpa"}
        try:
            import accelerate  # noqa: F401
            kwargs["device_map"] = {"": device}
            self.model = LlavaOnevisionForConditionalGeneration.from_pretrained(MODEL_DIR, **kwargs).eval()
        except ImportError:
            self.model = LlavaOnevisionForConditionalGeneration.from_pretrained(MODEL_DIR, **kwargs).to(device).eval()
        sig = SiglipVisionModel.from_pretrained(SIGLIP_DIR, torch_dtype=self.dtype, low_cpu_mem_usage=True)
        self.post_ln = sig.vision_model.post_layernorm.to(device).eval()
        self.head = sig.vision_model.head.to(device).eval()
        del sig
        self.lm = self.model.language_model
        self.embed = self.lm.get_input_embeddings()
        self.tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        self.newline = self.model.image_newline.detach().to(device=device, dtype=self.dtype).reshape(1, -1)
        self.prefix_ids = self.tok(SYSTEM_PREFIX, add_special_tokens=False).input_ids
        self.letter_ids = {}
        for letter in "ABCDEFGH":
            ids = self.tok(letter, add_special_tokens=False).input_ids
            if len(ids) != 1:
                raise ValueError(f"option letter {letter} is not a single token")
            self.letter_ids[letter] = ids[0]
        with torch.no_grad():
            self.prefix_emb = self.embed(torch.tensor(self.prefix_ids, device=device))

    def encode(self, frames: np.ndarray, batch: int = 32) -> dict:
        torch = self.torch
        F = torch.nn.functional
        toks, sal, glob = [], [], []
        with torch.no_grad():
            for s in range(0, len(frames), batch):
                x = torch.from_numpy(np.ascontiguousarray(frames[s:s + batch])).to(self.device)
                x = x.permute(0, 3, 1, 2).to(torch.float32).div_(255.0).sub_(0.5).div_(0.5).to(self.dtype)
                hs = self.model.vision_tower(x, output_hidden_states=True).hidden_states[-1]
                h = self.post_ln(hs)
                probe = self.head.probe.repeat(h.shape[0], 1, 1)
                att_out, att_w = self.head.attention(probe, h, h, need_weights=True, average_attn_weights=True)
                pooled = att_out + self.head.mlp(self.head.layernorm(att_out))
                side = int(math.isqrt(hs.shape[1]))
                ps = math.ceil(side / 2)
                w = F.interpolate(att_w.reshape(-1, 1, side, side).float(), size=(ps, ps), mode="bilinear")
                feats = self.model.multi_modal_projector(hs)
                dim = feats.shape[-1]
                feats = F.interpolate(feats.view(-1, side, side, dim).permute(0, 3, 1, 2), size=(ps, ps), mode="bilinear")
                toks.append(feats.permute(0, 2, 3, 1).reshape(feats.shape[0], -1, dim).to(torch.float16))
                sal.append(w.reshape(w.shape[0], -1).cpu())
                glob.append(pooled[:, 0].float().cpu())
        return {"tokens": torch.cat(toks), "salience": torch.cat(sal).numpy(), "global": torch.cat(glob).numpy()}

    def answer(self, video_emb, positions: np.ndarray, question: dict) -> tuple[str, np.ndarray]:
        """Option-letter logits after the prompt, with the video tokens at their original positions."""
        torch = self.torch
        text = "\n" + question["prompt"] + USER_SUFFIX + question["answer_prefix"]
        suf_ids = self.tok(text, add_special_tokens=False).input_ids
        p = len(self.prefix_ids)
        with torch.no_grad():
            suf = self.embed(torch.tensor(suf_ids, device=self.device))
            emb = torch.cat([self.prefix_emb, video_emb, self.newline, suf], dim=0)[None]
            pos = np.concatenate([np.arange(p), p + positions, [p + TOTAL_TOKENS],
                                  p + TOTAL_TOKENS + 1 + np.arange(len(suf_ids))])
            pos_t = torch.from_numpy(pos.astype(np.int64)).to(self.device)[None]
            hidden = self.lm.model(inputs_embeds=emb, position_ids=pos_t, use_cache=False).last_hidden_state
            logits = self.lm.lm_head(hidden[0, -1]).float()
        letters = question["options"]
        lg = logits[[self.letter_ids[l] for l in letters]].cpu().numpy()
        return letters[int(np.argmax(lg))], lg


# --------------------------------------------------------------------------
# Methods
# --------------------------------------------------------------------------


def discover(paths: list[Path]) -> list[dict]:
    methods, used = [], set()
    for path in paths:
        entry = {"path": str(path), "manifest": None, "error": None}
        name = re.sub(r"[^A-Za-z0-9_.\-]", "_", path.stem).lstrip("_.-") or "method"
        try:
            manifest = json.loads(path.read_text())
            if not isinstance(manifest, dict):
                raise ValueError("manifest must be a JSON object")
            cand = manifest.get("method")
            if isinstance(cand, str) and NAME_RE.match(cand.strip().lstrip("_.-")):
                name = cand.strip().lstrip("_.-")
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


def run_method(entry: dict, input_dir: Path, out_path: Path) -> str | None:
    log_path = out_path.with_suffix(".log")
    command = (entry["manifest"]["command"]
               .replace("{input}", shlex.quote(str(input_dir)))
               .replace("{output}", shlex.quote(str(out_path))))
    try:
        with log_path.open("w") as log:
            proc = subprocess.run(["bash", "-c", command], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=METHOD_TIMEOUT)
    except subprocess.TimeoutExpired:
        return f"timed out after {METHOD_TIMEOUT}s"
    if proc.returncode != 0:
        return f"command exited with {proc.returncode}: {log_path.read_text(errors='replace')[-600:]}"
    if not out_path.exists():
        return "command produced no output file"
    return None


def _int(arr, what: str) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 1 or a.dtype.kind not in "iu":
        raise ValueError(f"{what} must be a 1-d integer array")
    return a.astype(np.int64)


def parse_output(path: Path, video_ids: np.ndarray, budget: int) -> dict:
    """Validate a method output; returns video_id -> (positions, owner, src_index, src_weight)."""
    with np.load(path, allow_pickle=False) as z:
        arrs = {k: z[k] for k in ("video_ids", "keep_ptr", "positions", "src_ptr", "src_index", "src_weight")}
    vids = _int(arrs["video_ids"], "video_ids")
    keep_ptr = _int(arrs["keep_ptr"], "keep_ptr")
    pos = _int(arrs["positions"], "positions")
    src_ptr = _int(arrs["src_ptr"], "src_ptr")
    src_idx = _int(arrs["src_index"], "src_index")
    w = np.asarray(arrs["src_weight"])
    if w.ndim != 1 or w.dtype.kind != "f":
        raise ValueError("src_weight must be a 1-d float array")
    w = w.astype(np.float64)
    if len(keep_ptr) != len(vids) + 1 or keep_ptr[0] != 0 or keep_ptr[-1] != len(pos) or np.any(np.diff(keep_ptr) < 0):
        raise ValueError("keep_ptr must be offsets of length len(video_ids)+1 into positions")
    if len(src_ptr) != len(pos) + 1 or src_ptr[0] != 0 or src_ptr[-1] != len(src_idx) or np.any(np.diff(src_ptr) < 1):
        raise ValueError("src_ptr must be offsets of length len(positions)+1 with at least one source per token")
    if len(w) != len(src_idx):
        raise ValueError("src_weight must align with src_index")
    if len(np.unique(vids)) != len(vids):
        raise ValueError("duplicate video_id")
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("merge weights must be finite and non-negative")
    if len(src_idx) and (src_idx.min() < 0 or src_idx.max() >= TOTAL_TOKENS):
        raise ValueError(f"source index outside [0, {TOTAL_TOKENS})")
    sums = np.add.reduceat(w, src_ptr[:-1]) if len(w) else np.zeros(0)
    if np.any(np.abs(sums - 1.0) > WEIGHT_TOL):
        raise ValueError("the merge weights of every retained token must sum to 1")
    row = {int(v): i for i, v in enumerate(vids)}
    out = {}
    for vid in (int(v) for v in video_ids):
        if vid not in row:
            raise ValueError(f"missing video_id {vid}")
        i = row[vid]
        a, b = keep_ptr[i], keep_ptr[i + 1]
        p = pos[a:b]
        if len(p) < 1 or len(p) > budget:
            raise ValueError(f"video {vid} retains {len(p)} tokens, allowed 1..{budget}")
        if p.min() < 0 or p.max() >= TOTAL_TOKENS:
            raise ValueError(f"video {vid} has a position outside [0, {TOTAL_TOKENS})")
        if len(np.unique(p)) != len(p):
            raise ValueError(f"video {vid} has duplicate positions")
        s0, s1 = src_ptr[a], src_ptr[b]
        counts = np.diff(src_ptr[a:b + 1])
        owner = np.repeat(np.arange(len(p)), counts)
        ww = w[s0:s1] / np.repeat(sums[a:b], counts)
        out[vid] = (p, owner, src_idx[s0:s1], ww)
    return out


def build_video_embeddings(torch, tokens, parsed) -> tuple:
    """Retained tokens rebuilt by the evaluator from the original tokens and the merge weights."""
    p, owner, src, w = parsed
    order = np.argsort(p, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    # Dense merge matrix (at most budget x 6272) and one fp32 GEMM: bit-reproducible, unlike sparse kernels.
    W = np.zeros((len(p), TOTAL_TOKENS), dtype=np.float64)
    np.add.at(W, (rank[owner], src), w)
    emb = torch.from_numpy(W.astype(np.float32)).to(tokens.device) @ tokens.float()
    return emb.to(tokens.dtype), p[order]


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------


def aggregate(records: list[dict], kept: list[int]) -> tuple[dict, dict]:
    by_bench: dict[str, list] = {b: [] for b in BENCHES}
    groups: dict[str, list] = {}
    for r in records:
        by_bench[r["bench"]].append(r)
        groups.setdefault(f"{r['bench']}/{r['group']}", []).append(r["correct"])
    present = [b for b in BENCHES if by_bench[b]]
    acc = {b: 100.0 * float(np.mean([r["correct"] for r in by_bench[b]])) if by_bench[b] else 0.0 for b in BENCHES}
    prob = [100.0 * float(np.mean([r["prob"] for r in by_bench[b]])) for b in present]
    metrics = {"avg_accuracy": float(np.mean([acc[b] for b in present])) if present else 0.0}
    metrics.update({f"{b}_accuracy": acc[b] for b in BENCHES})
    metrics["correct_option_probability"] = float(np.mean(prob)) if prob else 0.0
    metrics["retained_token_ratio"] = 100.0 * float(np.mean(kept)) / TOTAL_TOKENS if kept else 100.0
    metrics["avg_retained_tokens"] = float(np.mean(kept)) if kept else float(TOTAL_TOKENS)
    for k, v in metrics.items():
        if not np.isfinite(v):
            raise ValueError(f"non-finite metric {k}")
    detail = {"questions": {b: len(by_bench[b]) for b in BENCHES},
              "group_accuracy": {g: round(100.0 * float(np.mean(v)), 2) for g, v in sorted(groups.items())}}
    return metrics, detail


def score_records(model, emb, positions, questions: list[dict]) -> list[dict]:
    recs = []
    for q in questions:
        pred, lg = model.answer(emb, positions, q)
        z = np.exp(lg - lg.max())
        prob = float(z[q["options"].index(q["answer"])] / z.sum())
        recs.append({"qid": q["qid"], "bench": q["bench"], "group": q["group"],
                     "correct": float(pred == q["answer"]), "prob": prob})
    return recs


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", type=Path, nargs="*", default=None,
                        help="method manifests (default: every outputs/*.json)")
    parser.add_argument("--scores", type=Path, default=ROOT / "scoring" / "scores_test.json")
    parser.add_argument("--per-question", type=Path, default=None,
                        help="optional file for per-question correctness (paired noise analysis)")
    parser.add_argument("--full-tokens", type=Path, default=None,
                        help="also score the unpruned model (all 6272 tokens) into this file")
    parser.add_argument("--max-shards", type=int, default=None, help="smoke tests only")
    args = parser.parse_args()

    if args.scores.exists():
        args.scores.unlink()
    paths = args.outputs if args.outputs else sorted((ROOT / "outputs").glob("*.json"))
    methods = discover([Path(p) for p in paths])
    names = [m["name"] for m in methods] or ["missing_method"]
    results = {exp: {} for exp in EXPERIMENTS}
    status: dict[str, dict] = {n: {"manifest": m["path"]} for n, m in zip(names, methods)}
    details: dict[str, dict] = {}
    per_question: dict = {}
    started = time.time()
    state = {exp: {m["name"]: {"reason": m["error"], "records": [], "kept": []} for m in methods} for exp in EXPERIMENTS}
    full = {"records": [], "kept": []}
    data_error = None

    tmp_root = ROOT / "tmp"
    try:  # method inputs are a few GB per shard: use shared memory when the node has room
        st = os.statvfs("/dev/shm")
        if st.f_bavail * st.f_frsize > 64 * (1 << 30):
            tmp_root = Path("/dev/shm")
    except OSError:
        pass
    tmp_root.mkdir(exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="heldout_", dir=str(tmp_root)))
    try:
        try:
            manifest = json.loads((ASSETS / "test_frames_manifest.json").read_text())
            with np.load(ASSETS / "test_fingerprint.npz", allow_pickle=False) as z:
                fingerprints = {str(k): z["fingerprint"][i] for i, k in enumerate(z["keys"])}
            shards = sorted(int(s) for s in manifest["shards"]) if methods else []
            if args.max_shards is not None:
                shards = shards[: args.max_shards]
            id_of = {k: 100000 + i for i, k in enumerate(manifest["keys"])}
            missing = [s for s in shards if not (CACHE / f"test_frames_{s:03d}.enc").exists()]
            if missing:
                raise FileNotFoundError(f"held-out frame shards missing: {missing[:5]} (run eval/test/build_test_set.py)")
            check_models()
            questions = load_questions()
            import torch
            model = VideoQAModel("cuda" if torch.cuda.is_available() else "cpu")
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            data_error = f"held-out data or model unavailable: {exc}"
            shards = []

        for shard in shards:
            if data_error:
                break
            try:
                keys, frames = load_frame_shard(shard, manifest["shards"][str(shard)], fingerprints)
                enc = model.encode(frames.reshape(-1, 384, 384, 3))
                del frames
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                data_error = f"held-out data error (shard {shard}): {exc}"
                break
            n = len(keys)
            tokens = enc["tokens"].reshape(n, TOTAL_TOKENS, -1)
            vids = np.asarray([id_of[k] for k in keys], dtype=np.int64)
            shard_dir = workdir / f"shard_{shard:03d}"
            shard_dir.mkdir()
            feat_path = shard_dir / "features.npz"
            np.savez(feat_path,
                     token_features=tokens.reshape(n, FRAMES, TOKENS_PER_FRAME, -1).cpu().numpy(),
                     frame_features=enc["global"].reshape(n, FRAMES, -1).astype(np.float32),
                     salience=enc["salience"].reshape(n, FRAMES, TOKENS_PER_FRAME).astype(np.float32),
                     video_ids=vids)
            if args.full_tokens is not None:
                allpos = np.arange(TOTAL_TOKENS)
                for i, k in enumerate(keys):
                    full["records"] += score_records(model, tokens[i], allpos, questions.get(k, []))
                    full["kept"].append(TOTAL_TOKENS)
            for exp in EXPERIMENTS:
                in_dir = workdir / f"shard_{shard:03d}_{exp}"
                in_dir.mkdir()
                os.link(feat_path, in_dir / "features.npz")
                (in_dir / "task.json").write_text(json.dumps({
                    "experiment": exp, "retention_ratio": EXPERIMENTS[exp]["retention"],
                    "budget_per_video": budget_tokens(exp), "frames": FRAMES,
                    "tokens_per_frame": TOKENS_PER_FRAME, "grid": [14, 14]}))
                for m in methods:
                    st = state[exp][m["name"]]
                    if st["reason"] is not None:
                        continue
                    t0 = time.time()
                    out_path = workdir / f"{m['name']}__{exp}__{shard}.npz"
                    reason = run_method(m, in_dir, out_path)
                    if reason is None:
                        try:
                            parsed = parse_output(out_path, vids, budget_tokens(exp))
                            for i, k in enumerate(keys):
                                emb, pos = build_video_embeddings(torch, tokens[i], parsed[int(vids[i])])
                                st["records"] += score_records(model, emb, pos, questions.get(k, []))
                                st["kept"].append(len(pos))
                        except Exception as exc:  # noqa: BLE001
                            reason = f"invalid output: {exc}"
                    out_path.unlink(missing_ok=True)
                    if reason is not None:
                        st["reason"] = f"shard {shard}: {reason}"
                        print(f"[{exp}] {m['name']}: FAILED on shard {shard} ({reason[:300]})", flush=True)
                    else:
                        print(f"[{exp}] {m['name']}: shard {shard} done in {time.time() - t0:.0f}s", flush=True)
                shutil.rmtree(in_dir, ignore_errors=True)
            shutil.rmtree(shard_dir, ignore_errors=True)
            del tokens, enc
            if "torch" in sys.modules:
                sys.modules["torch"].cuda.empty_cache()

        for exp in EXPERIMENTS:
            for m in methods:
                st = state[exp][m["name"]]
                reason = data_error or st["reason"]
                metrics = None
                if reason is None:
                    try:
                        if not st["records"]:
                            raise ValueError("no held-out question was scored")
                        metrics, detail = aggregate(st["records"], st["kept"])
                        details.setdefault(m["name"], {})[exp] = detail
                        per_question.setdefault(m["name"], {})[exp] = {r["qid"]: [r["correct"], round(r["prob"], 5)]
                                                                     for r in st["records"]}
                    except Exception as exc:  # noqa: BLE001
                        reason = f"invalid output: {exc}"
                if metrics is None:
                    metrics = worst_metrics(exp)
                    status[m["name"]][exp] = f"failed: {reason}"
                    print(f"[{exp}] {m['name']}: FAILED ({reason[:300]})", flush=True)
                else:
                    status[m["name"]][exp] = "ok"
                    print(f"[{exp}] {m['name']}: avg_accuracy {metrics['avg_accuracy']:.2f}", flush=True)
                results[exp][m["name"]] = metrics
        if not methods:
            for exp in EXPERIMENTS:
                results[exp]["missing_method"] = worst_metrics(exp)
            status["missing_method"] = {exp: "failed: no method manifest under outputs/" for exp in EXPERIMENTS}
    except Exception:  # noqa: BLE001 - never leave without a score file
        traceback.print_exc()
        for name in names:
            for exp in EXPERIMENTS:
                results[exp].setdefault(name, worst_metrics(exp))
                status.setdefault(name, {}).setdefault(exp, "failed: evaluator error")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    scores = {
        "_metadata": {
            "slice": "test",
            "scoring_model": "llava-onevision-qwen2-7b-ov (frozen, fp16)",
            "budgets": {exp: budget_tokens(exp) for exp in EXPERIMENTS},
            "status": status,
            "details": details,
            "elapsed_seconds": round(time.time() - started, 1),
        },
        "experiments": {exp: {"results": results[exp]} for exp in EXPERIMENTS},
    }
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(scores, indent=2) + "\n")
    if args.per_question is not None:
        args.per_question.parent.mkdir(parents=True, exist_ok=True)
        args.per_question.write_text(json.dumps(per_question))
    if args.full_tokens is not None and full["records"]:
        metrics, detail = aggregate(full["records"], full["kept"])
        args.full_tokens.parent.mkdir(parents=True, exist_ok=True)
        args.full_tokens.write_text(json.dumps({"metrics": metrics, "detail": detail,
                                                "per_question": {r["qid"]: [r["correct"], round(r["prob"], 5)]
                                                                 for r in full["records"]}}, indent=1))
    print(args.scores)


if __name__ == "__main__":
    main()
