"""One-time split of the public benchmarks into a public train split and a hidden test split.

Reads the public question files fetched by ``scripts/download.sh`` into
``eval/test/downloads/meta/`` (VideoMME, MVBench, MLVU-dev; they contain the
answers of every question, which is why they live under ``eval/test/``) and writes

* ``data/benchmark/train_questions.json`` - train questions WITH answers (public)
* ``data/benchmark/train_videos.json``    - the videos those questions use
* ``eval/test/assets/test_videos.json``   - the held-out videos (no questions)
* ``eval/test/assets/test_questions.enc`` - held-out questions and answers, encrypted

The split is by video, seeded, and stratified per benchmark / duration class /
task.  Everything is committed, so a fresh clone never has to rerun this script
(it needs ``pyarrow`` to read the parquet files).

    python eval/test/make_split.py
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
META = Path(__file__).resolve().parent / "downloads" / "meta"
ASSETS = Path(__file__).resolve().parent / "assets"
TRAIN_DIR = ROOT / "data" / "benchmark"

SEED = 20250314
# VideoMME: videos per duration class (train, test)
VIDEOMME_PER_CLASS = (36, 144)
# MVBench: questions per task (train, test); NTU RGB+D (fine_grained_pose) needs a manual licence and is excluded
MVBENCH_PER_TASK = (20, 80)
# MLVU-dev: fraction of each task's videos used, and the train share of those
MLVU_FRACTION = 0.5
MLVU_TRAIN_SHARE = 0.2

MVBENCH_TASKS = {
    # task: (zip, folder inside the zip, kind, use the start/end bound) - MVBench's official data list
    "action_sequence": ("star", "star/Charades_v1_480", "video", True),
    "action_prediction": ("star", "star/Charades_v1_480", "video", True),
    "action_antonym": ("ssv2_video", "ssv2_video", "video", False),
    "fine_grained_action": ("Moments_in_Time_Raw", "Moments_in_Time_Raw/videos", "video", False),
    "unexpected_action": ("FunQA_test", "FunQA_test/test", "video", False),
    "object_existence": ("clevrer", "clevrer/video_validation", "video", False),
    "object_interaction": ("star", "star/Charades_v1_480", "video", True),
    "object_shuffle": ("perception", "perception/videos", "video", False),
    "moving_direction": ("clevrer", "clevrer/video_validation", "video", False),
    "action_localization": ("sta", "sta/sta_video", "video", True),
    "scene_transition": ("scene_qa", "scene_qa/video", "video", False),
    "action_count": ("perception", "perception/videos", "video", False),
    "moving_count": ("clevrer", "clevrer/video_validation", "video", False),
    "moving_attribute": ("clevrer", "clevrer/video_validation", "video", False),
    "state_change": ("perception", "perception/videos", "video", False),
    "character_order": ("perception", "perception/videos", "video", False),
    "egocentric_navigation": ("vlnqa", "vlnqa", "video", False),
    "episodic_reasoning": ("tvqa", "tvqa/frames_fps3_hq", "frames", True),
    "counterfactual_inference": ("clevrer", "clevrer/video_validation", "video", False),
}

LETTERS = "ABCDEFGH"
TEST_KEY = 0x5F3A1C9E77B2D4086E1F2A3B4C5D6E7F  # must match eval/test/evaluate.py


def _keystream(n: int, tag: str) -> np.ndarray:
    tag_int = int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "little")
    seed = [TEST_KEY & ((1 << 64) - 1), TEST_KEY >> 64, tag_int]
    return np.frombuffer(np.random.Generator(np.random.PCG64(seed)).bytes(n), dtype=np.uint8)


def encrypt(data: bytes, tag: str) -> bytes:
    arr = np.frombuffer(data, dtype=np.uint8)
    return np.bitwise_xor(arr, _keystream(len(arr), tag)).tobytes()


# --------------------------------------------------------------------------
# Prompts (lmms-eval task prompts used by the paper; the answer is read as the
# option letter the model emits first, after the benchmark's answer prefix)
# --------------------------------------------------------------------------


def videomme_prompt(row: dict) -> tuple[str, str]:
    option_prompt = ("Select the best answer to the following multiple-choice question based on the video and "
                     "the subtitles. Respond with only the letter (A, B, C, or D) of the correct option.")
    question = row["question"] + "\n" + "\n".join(row["options"])
    post_prompt = "\nAnswer with the option's letter from the given choices directly."
    return option_prompt + "\n" + question + "\n" + post_prompt, ""


def mvbench_prompt(row: dict) -> tuple[str, str]:
    opts = "".join(f"({LETTERS[i]}) {c}\n" for i, c in enumerate(row["candidates"]))
    return "Question:" + row["question"] + "\nOption:\n" + opts + "Only give the best option.\n", "Best option: ("


def mlvu_prompt(row: dict) -> tuple[str, str]:
    return "\n" + row["question"] + "\nOnly give the best option.\n", "Best option: ("


# --------------------------------------------------------------------------


def load_videomme() -> list[dict]:
    import pyarrow.parquet as pq
    rows = pq.read_table(META / "videomme_test.parquet").to_pylist()
    out = []
    for r in rows:
        prompt, prefix = videomme_prompt(r)
        out.append({"bench": "videomme", "group": r["duration"], "task": r["task_type"],
                    "video_key": f"videomme/{r['videoID']}", "qid": f"videomme/{r['question_id']}",
                    "prompt": prompt, "answer_prefix": prefix, "options": list(LETTERS[:len(r["options"])]),
                    "answer": r["answer"].strip(),
                    "video": {"key": f"videomme/{r['videoID']}", "bench": "videomme", "file": f"{r['videoID']}.mp4",
                              "kind": "video", "start": None, "end": None, "fps": None}})
    return out


def load_mlvu() -> list[dict]:
    import pyarrow.parquet as pq
    rows = pq.read_table(META / "mlvu_dev_test.parquet").to_pylist()
    out = []
    for r in rows:
        prompt, prefix = mlvu_prompt(r)
        stem = r["video_name"].rsplit(".", 1)[0]
        out.append({"bench": "mlvu", "group": r["task_type"], "task": r["task_type"],
                    "video_key": f"mlvu/{stem}", "qid": f"mlvu/{r['task_type']}/{r['question_id']}/{stem}",
                    "prompt": prompt, "answer_prefix": prefix, "options": list(LETTERS[:len(r["candidates"])]),
                    "answer": r["answer"].strip(),
                    "video": {"key": f"mlvu/{stem}", "bench": "mlvu", "file": r["video_name"], "kind": "video",
                              "start": None, "end": None, "fps": None}})
    return out


def load_mvbench() -> list[dict]:
    out = []
    for task, (zipname, folder, kind, bound) in MVBENCH_TASKS.items():
        rows = json.loads((META / "mvbench" / f"{task}.json").read_text())
        for i, r in enumerate(rows):
            if len(r["candidates"]) < 2:
                continue  # five single-option questions carry no information
            start = float(r["start"]) if bound and "start" in r else None
            end = float(r["end"]) if bound and "end" in r else None
            key = f"mvbench/{folder}/{r['video']}" + (f"@{start:.3f}-{end:.3f}" if start is not None else "")
            prompt, prefix = mvbench_prompt(r)
            out.append({"bench": "mvbench", "group": task, "task": task, "video_key": key,
                        "qid": f"mvbench/{task}/{i}", "prompt": prompt, "answer_prefix": prefix,
                        "options": list(LETTERS[:len(r["candidates"])]),
                        "answer": LETTERS[r["candidates"].index(r["answer"])],
                        "video": {"key": key, "bench": "mvbench", "zip": zipname, "file": f"{folder}/{r['video']}",
                                  "kind": kind, "start": start, "end": end,
                                  "fps": float(r.get("fps", 3)) if kind == "frames" else None}})
    return out


def split() -> tuple[list[dict], list[dict]]:
    rng = random.Random(SEED)
    train, test = [], []

    # VideoMME: per duration class, sample whole videos.
    vm = load_videomme()
    by_class = defaultdict(lambda: defaultdict(list))
    for q in vm:
        by_class[q["group"]][q["video_key"]].append(q)
    for cls in sorted(by_class):
        vids = sorted(by_class[cls])
        rng.shuffle(vids)
        n_tr, n_te = VIDEOMME_PER_CLASS
        for v in vids[:n_tr]:
            train += by_class[cls][v]
        for v in vids[n_tr:n_tr + n_te]:
            test += by_class[cls][v]

    # MVBench: per task, sample questions; a video file shared by both splits goes to train.
    mv = load_mvbench()
    by_task = defaultdict(list)
    for q in mv:
        by_task[q["task"]].append(q)
    tr_files: set = set()
    mv_train, mv_test = [], []
    for task in sorted(by_task):
        qs = sorted(by_task[task], key=lambda q: q["qid"])
        rng.shuffle(qs)
        n_tr, n_te = MVBENCH_PER_TASK
        mv_train += qs[:n_tr]
        mv_test += qs[n_tr:n_tr + n_te]
    tr_files = {q["video"]["file"] for q in mv_train}
    train += mv_train
    test += [q for q in mv_test if q["video"]["file"] not in tr_files]

    # MLVU: per task, sample a fraction of the videos, then split those videos.
    ml = load_mlvu()
    by_task = defaultdict(lambda: defaultdict(list))
    for q in ml:
        by_task[q["task"]][q["video_key"]].append(q)
    for task in sorted(by_task):
        vids = sorted(by_task[task])
        rng.shuffle(vids)
        k = round(MLVU_FRACTION * len(vids))
        n_tr = round(MLVU_TRAIN_SHARE * k)
        for v in vids[:n_tr]:
            train += by_task[task][v]
        for v in vids[n_tr:k]:
            test += by_task[task][v]
    # A video used by both splits (possible across MLVU tasks) stays in train only.
    tr_keys = {q["video_key"] for q in train}
    test = [q for q in test if q["video_key"] not in tr_keys]
    return train, test


def videos_of(questions: list[dict]) -> list[dict]:
    seen = {}
    for q in questions:
        seen.setdefault(q["video_key"], q["video"])
    return [seen[k] for k in sorted(seen)]


def main() -> None:
    train, test = split()
    strip = lambda q: {k: v for k, v in q.items() if k != "video"}  # noqa: E731
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    (TRAIN_DIR / "train_questions.json").write_text(json.dumps([strip(q) for q in train], indent=0) + "\n")
    (TRAIN_DIR / "train_videos.json").write_text(json.dumps(videos_of(train), indent=0) + "\n")
    (ASSETS / "test_videos.json").write_text(json.dumps(videos_of(test), indent=0) + "\n")
    blob = json.dumps([strip(q) for q in test]).encode()
    (ASSETS / "test_questions.enc").write_bytes(encrypt(blob, "test/questions"))
    for name, qs in (("train", train), ("test", test)):
        per = defaultdict(int)
        for q in qs:
            per[q["bench"]] += 1
        print(name, len(qs), "questions,", len(videos_of(qs)), "videos", dict(per))


if __name__ == "__main__":
    main()
