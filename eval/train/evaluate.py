"""Train-split evaluator: video-token pruning scored by LLaVA-OneVision-7B video QA.

Usage (no arguments scores every method registered under ``outputs/*.json``):

    python eval/train/evaluate.py [--outputs outputs/a.json ...] [--scores scoring/scores_train.json]

Same contract and measurement as the hidden evaluator, on the public train split:
the method inputs are the precomputed shards ``data/downloads/train/shard_XXX.npz``
(built by ``data/build_train.py``) and the questions with their answers are
``data/benchmark/train_questions.json``.  For every shard and experiment the
method command is run on an input directory holding ``features.npz`` and
``task.json``; its ``.npz`` output (retained positions, convex merge weights)
is validated, every retained token is rebuilt here from the original tokens and
placed at its original position, and LLaVA-OneVision-7B answers each question.
Raw outputs are kept under ``outputs/runs/train/`` for inspection.

Any failure on any shard gives that method the worst value of every metric of
the experiment.  This file shares no code with ``eval/test/``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS (set before CUDA starts)

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "data" / "downloads" / "train"
QUESTIONS = ROOT / "data" / "benchmark" / "train_questions.json"
MODEL_DIR = ROOT / "data" / "downloads" / "llava-onevision-qwen2-7b-ov-hf"
RUNS = ROOT / "outputs" / "runs" / "train"

EXPERIMENTS = {
    "videoqa_r10": {"retention": 0.10},
    "videoqa_r5": {"retention": 0.05},
}
FRAMES = 32
TOKENS_PER_FRAME = 196
TOTAL_TOKENS = FRAMES * TOKENS_PER_FRAME
BENCHES = ("videomme", "mvbench", "mlvu")
WEIGHT_TOL = 1e-3
METHOD_TIMEOUT = 3600
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,79}$")
SYSTEM_PREFIX = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
USER_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"


def budget_tokens(exp: str) -> int:
    return FRAMES * int(TOKENS_PER_FRAME * EXPERIMENTS[exp]["retention"])


def worst_metrics(exp: str) -> dict:
    out = {"avg_accuracy": 0.0}
    out.update({f"{b}_accuracy": 0.0 for b in BENCHES})
    out.update({"correct_option_probability": 0.0, "retained_token_ratio": 100.0,
                "avg_retained_tokens": float(TOTAL_TOKENS)})
    return out


class QAScorer:
    """Frozen LLaVA-OneVision-7B language model answering multiple-choice questions."""

    def __init__(self, device: str):
        import torch
        from transformers import AutoTokenizer, LlavaOnevisionForConditionalGeneration

        self.torch, self.device = torch, device
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
        kwargs = {"torch_dtype": torch.float16, "low_cpu_mem_usage": True, "attn_implementation": "sdpa"}
        try:
            import accelerate  # noqa: F401
            kwargs["device_map"] = {"": device}
            model = LlavaOnevisionForConditionalGeneration.from_pretrained(MODEL_DIR, **kwargs)
        except ImportError:
            model = LlavaOnevisionForConditionalGeneration.from_pretrained(MODEL_DIR, **kwargs).to(device)
        model.eval()
        self.lm = model.language_model
        self.embed = self.lm.get_input_embeddings()
        self.newline = model.image_newline.detach().to(device=device, dtype=torch.float16).reshape(1, -1)
        del model.vision_tower
        self.tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        self.prefix_ids = self.tok(SYSTEM_PREFIX, add_special_tokens=False).input_ids
        self.letter_ids = {}
        for letter in "ABCDEFGH":
            ids = self.tok(letter, add_special_tokens=False).input_ids
            if len(ids) != 1:
                raise ValueError(f"option letter {letter} is not a single token")
            self.letter_ids[letter] = ids[0]
        with torch.no_grad():
            self.prefix_emb = self.embed(torch.tensor(self.prefix_ids, device=device))

    def answer(self, video_emb, positions: np.ndarray, question: dict) -> tuple[str, np.ndarray]:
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
        except Exception as exc:  # noqa: BLE001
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


def _ints(a, what: str) -> np.ndarray:
    a = np.asarray(a)
    if a.ndim != 1 or a.dtype.kind not in "iu":
        raise ValueError(f"{what} must be a 1-d integer array")
    return a.astype(np.int64)


def validate(path: Path, video_ids: np.ndarray, budget: int) -> dict:
    with np.load(path, allow_pickle=False) as z:
        vids, keep_ptr, pos = _ints(z["video_ids"], "video_ids"), _ints(z["keep_ptr"], "keep_ptr"), _ints(z["positions"], "positions")
        src_ptr, src_idx, w = _ints(z["src_ptr"], "src_ptr"), _ints(z["src_index"], "src_index"), np.asarray(z["src_weight"])
    if w.ndim != 1 or w.dtype.kind != "f" or len(w) != len(src_idx):
        raise ValueError("src_weight must be a 1-d float array aligned with src_index")
    w = w.astype(np.float64)
    if len(keep_ptr) != len(vids) + 1 or keep_ptr[0] != 0 or keep_ptr[-1] != len(pos) or np.any(np.diff(keep_ptr) < 0):
        raise ValueError("keep_ptr must be offsets of length len(video_ids)+1 into positions")
    if len(src_ptr) != len(pos) + 1 or src_ptr[0] != 0 or src_ptr[-1] != len(src_idx) or np.any(np.diff(src_ptr) < 1):
        raise ValueError("src_ptr must be offsets of length len(positions)+1 with at least one source per token")
    if len(set(vids.tolist())) != len(vids):
        raise ValueError("duplicate video_id")
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("merge weights must be finite and non-negative")
    if len(src_idx) and (src_idx.min() < 0 or src_idx.max() >= TOTAL_TOKENS):
        raise ValueError("source index out of range")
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
        if not 1 <= len(p) <= budget:
            raise ValueError(f"video {vid} retains {len(p)} tokens, allowed 1..{budget}")
        if p.min() < 0 or p.max() >= TOTAL_TOKENS or len(set(p.tolist())) != len(p):
            raise ValueError(f"video {vid}: positions out of range or duplicated")
        counts = np.diff(src_ptr[a:b + 1])
        owner = np.repeat(np.arange(len(p)), counts)
        s0, s1 = src_ptr[a], src_ptr[b]
        out[vid] = (p, owner, src_idx[s0:s1], w[s0:s1] / np.repeat(sums[a:b], counts))
    return out


def merged_tokens(torch, tokens, entry) -> tuple:
    p, owner, src, w = entry
    order = np.argsort(p, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    W = np.zeros((len(p), TOTAL_TOKENS), dtype=np.float64)   # dense merge matrix: deterministic fp32 GEMM
    np.add.at(W, (rank[owner], src), w)
    emb = torch.from_numpy(W.astype(np.float32)).to(tokens.device) @ tokens.float()
    return emb.to(tokens.dtype), p[order]


def summarize(records: list[dict], kept: list[int]) -> tuple[dict, dict]:
    by = {b: [r for r in records if r["bench"] == b] for b in BENCHES}
    present = [b for b in BENCHES if by[b]]
    acc = {b: 100.0 * float(np.mean([r["correct"] for r in by[b]])) if by[b] else 0.0 for b in BENCHES}
    metrics = {"avg_accuracy": float(np.mean([acc[b] for b in present])) if present else 0.0}
    metrics.update({f"{b}_accuracy": acc[b] for b in BENCHES})
    metrics["correct_option_probability"] = (float(np.mean([100.0 * np.mean([r["prob"] for r in by[b]]) for b in present]))
                                             if present else 0.0)
    metrics["retained_token_ratio"] = 100.0 * float(np.mean(kept)) / TOTAL_TOKENS if kept else 100.0
    metrics["avg_retained_tokens"] = float(np.mean(kept)) if kept else float(TOTAL_TOKENS)
    if not all(np.isfinite(v) for v in metrics.values()):
        raise ValueError("non-finite metric")
    groups: dict[str, list] = {}
    for r in records:
        groups.setdefault(f"{r['bench']}/{r['group']}", []).append(r["correct"])
    return metrics, {"questions": {b: len(by[b]) for b in BENCHES},
                     "group_accuracy": {g: round(100.0 * float(np.mean(v)), 2) for g, v in sorted(groups.items())}}


def ask(model, emb, positions, questions: list[dict]) -> list[dict]:
    recs = []
    for q in questions:
        pred, lg = model.answer(emb, positions, q)
        z = np.exp(lg - lg.max())
        recs.append({"qid": q["qid"], "bench": q["bench"], "group": q["group"], "correct": float(pred == q["answer"]),
                     "prob": float(z[q["options"].index(q["answer"])] / z.sum())})
    return recs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", type=Path, nargs="*", default=None)
    parser.add_argument("--scores", type=Path, default=ROOT / "scoring" / "scores_train.json")
    parser.add_argument("--per-question", type=Path, default=None)
    parser.add_argument("--full-tokens", type=Path, default=None,
                        help="also score the unpruned model (all 6272 tokens) into this file")
    parser.add_argument("--max-shards", type=int, default=None)
    args = parser.parse_args()

    if args.scores.exists():
        args.scores.unlink()
    paths = args.outputs if args.outputs else sorted((ROOT / "outputs").glob("*.json"))
    methods = discover([Path(p) for p in paths])
    names = [m["name"] for m in methods] or ["missing_method"]
    results = {exp: {} for exp in EXPERIMENTS}
    status = {m["name"]: {"manifest": m["path"]} for m in methods}
    details, per_question = {}, {}
    state = {exp: {m["name"]: {"reason": m["error"], "records": [], "kept": []} for m in methods} for exp in EXPERIMENTS}
    full = {"records": [], "kept": []}
    started = time.time()
    RUNS.mkdir(parents=True, exist_ok=True)
    work = RUNS / "_inputs"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    data_error = None
    try:
        try:
            manifest = json.loads((TRAIN / "manifest.json").read_text())
            keys = manifest["keys"]
            shards = sorted(int(s) for s in manifest["shards"])
            if args.max_shards is not None:
                shards = shards[: args.max_shards]
            questions: dict[str, list] = {}
            for q in json.loads(QUESTIONS.read_text()):
                questions.setdefault(q["video_key"], []).append(q)
            import torch
            model = QAScorer("cuda" if torch.cuda.is_available() else "cpu")
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            data_error = f"train data or model unavailable: {exc} (run scripts/build_data.sh)"
            shards = []
        for shard in shards:
            src = TRAIN / f"shard_{shard:03d}.npz"
            with np.load(src, allow_pickle=False) as z:
                vids = z["video_ids"].astype(np.int64)
                tokens = torch.from_numpy(z["token_features"].reshape(len(vids), TOTAL_TOKENS, -1)).to(model.device)
            if args.full_tokens is not None:
                for i, vid in enumerate(vids):
                    full["records"] += ask(model, tokens[i], np.arange(TOTAL_TOKENS), questions.get(keys[vid], []))
                    full["kept"].append(TOTAL_TOKENS)
            for exp in EXPERIMENTS:
                in_dir = work / f"shard_{shard:03d}_{exp}"
                in_dir.mkdir()
                os.symlink(src.resolve(), in_dir / "features.npz")
                (in_dir / "task.json").write_text(json.dumps({
                    "experiment": exp, "retention_ratio": EXPERIMENTS[exp]["retention"],
                    "budget_per_video": budget_tokens(exp), "frames": FRAMES,
                    "tokens_per_frame": TOKENS_PER_FRAME, "grid": [14, 14]}))
                for m in methods:
                    st = state[exp][m["name"]]
                    if st["reason"] is not None:
                        continue
                    out_dir = RUNS / m["name"]
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out_path = out_dir / f"{exp}__{shard:03d}.npz"
                    out_path.unlink(missing_ok=True)
                    t0 = time.time()
                    reason = run_method(m, in_dir, out_path)
                    if reason is None:
                        try:
                            parsed = validate(out_path, vids, budget_tokens(exp))
                            for i, vid in enumerate(vids):
                                emb, pos = merged_tokens(torch, tokens[i], parsed[int(vid)])
                                st["records"] += ask(model, emb, pos, questions.get(keys[vid], []))
                                st["kept"].append(len(pos))
                        except Exception as exc:  # noqa: BLE001
                            reason = f"invalid output: {exc}"
                    if reason is not None:
                        st["reason"] = f"shard {shard}: {reason}"
                        print(f"[train {exp}] {m['name']}: FAILED on shard {shard} ({reason[:300]})", flush=True)
                    else:
                        print(f"[train {exp}] {m['name']}: shard {shard} done in {time.time() - t0:.0f}s", flush=True)
                shutil.rmtree(in_dir, ignore_errors=True)
            del tokens
            torch.cuda.empty_cache()
        for exp in EXPERIMENTS:
            for m in methods:
                st = state[exp][m["name"]]
                reason = data_error or st["reason"]
                metrics = None
                if reason is None:
                    try:
                        if not st["records"]:
                            raise ValueError("no train question was scored")
                        metrics, detail = summarize(st["records"], st["kept"])
                        details.setdefault(m["name"], {})[exp] = detail
                        per_question.setdefault(m["name"], {})[exp] = {r["qid"]: [r["correct"], round(r["prob"], 5)]
                                                                     for r in st["records"]}
                    except Exception as exc:  # noqa: BLE001
                        reason = f"invalid output: {exc}"
                if metrics is None:
                    metrics = worst_metrics(exp)
                    status[m["name"]][exp] = f"failed: {reason}"
                    print(f"[train {exp}] {m['name']}: FAILED ({reason[:300]})", flush=True)
                else:
                    status[m["name"]][exp] = "ok"
                    print(f"[train {exp}] {m['name']}: avg_accuracy {metrics['avg_accuracy']:.2f}", flush=True)
                results[exp][m["name"]] = metrics
        if not methods:
            for exp in EXPERIMENTS:
                results[exp]["missing_method"] = worst_metrics(exp)
            status["missing_method"] = {exp: "failed: no method manifest under outputs/" for exp in EXPERIMENTS}
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        for name in names:
            for exp in EXPERIMENTS:
                results[exp].setdefault(name, worst_metrics(exp))
                status.setdefault(name, {}).setdefault(exp, "failed: evaluator error")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    scores = {"_metadata": {"slice": "train", "scoring_model": "llava-onevision-qwen2-7b-ov (frozen, fp16)",
                            "budgets": {exp: budget_tokens(exp) for exp in EXPERIMENTS}, "status": status,
                            "details": details, "elapsed_seconds": round(time.time() - started, 1)},
              "experiments": {exp: {"results": results[exp]} for exp in EXPERIMENTS}}
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(scores, indent=2) + "\n")
    if args.per_question is not None:
        args.per_question.parent.mkdir(parents=True, exist_ok=True)
        args.per_question.write_text(json.dumps(per_question))
    if args.full_tokens is not None and full["records"]:
        metrics, detail = summarize(full["records"], full["kept"])
        args.full_tokens.parent.mkdir(parents=True, exist_ok=True)
        args.full_tokens.write_text(json.dumps({"metrics": metrics, "detail": detail,
                                                "per_question": {r["qid"]: [r["correct"], round(r["prob"], 5)]
                                                                 for r in full["records"]}}, indent=1))
    print(args.scores)


if __name__ == "__main__":
    main()
