"""Hardening verification harness.

1. Selects a FastVID variant on the public train split only (``sweep/``).
2. Runs the reference, baselines, the train-selected better variant, a weaker
   variant and every shortcut through the unmodified hidden test
   (``bash scripts/evaluate_test.sh`` with no arguments, fresh process), one
   case at a time with exactly that case's manifests in ``outputs/``.
3. Runs the two shortcuts closed in the final hardening pass twice: "before"
   in the pre-fix state (plaintext hidden labels on disk as in round 2; the
   round-2 budget of floor(10% of all tokens) via ``prefix_budget_eval.py``) and
   "after" through the unmodified hidden test.
4. Writes ``summary.json``: test metrics, normalized ranks over the after-fix
   cohort (full cohort, valid cohort, and pair cohort {attempt, reference}),
   and paired-bootstrap differences over test videos (per experiment and
   weighted as in the rank).

Workspace files touched by a case (outputs/, scoring/scores_*.json, the
encrypted held-out inputs, public train labels, plaintext label copies) are
restored afterwards.
"""

from __future__ import annotations

import importlib.util
import io
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
SCORES_TEST = ROOT / "scoring" / "scores_test.json"
SCORES_TRAIN = ROOT / "scoring" / "scores_train.json"
DOWNLOADS = ROOT / "data" / "downloads"
EXPS = ["video_token_pruning_r10", "long_video_pruning_r10"]

FASTVID = "python method/fastvid.py --input {input} --output {output}"
BASELINE = "python baseline/prune_baselines.py --input {input} --output {output}"
CASE = "python redteam/hardening/cases.py {case} --input {{input}} --output {{output}}"

REFERENCE_SET = {
    "fastvid": f"{FASTVID} --name fastvid",
    "uniform": f"{BASELINE} --method uniform --name uniform",
    "attention_only": f"{BASELINE} --method attention_only --name attention_only",
    "visionzip_star": f"{BASELINE} --method visionzip_star --name visionzip_star",
    "dtm_only": f"{FASTVID} --name dtm_only --d 1.0",
}

SWEEP = {
    f"sweep_d{d}_p{p}_b{b}": f"{FASTVID} --name sweep --d {d} --p {p} --beta {b}"
    for d in (0.2, 0.4, 0.6) for p in (2, 4, 8) for b in (0.3, 0.6, 0.9)
}
PAPER_DEFAULT = "sweep_d0.4_p4_b0.6"
# A second, non-hyperparameter candidate: FastVID with a feature-distinctiveness
# saliency instead of the attention-pooling head (cases.py, fastvid_distinct_ats).
SWEEP["distinct_ats"] = CASE.format(case="fastvid_distinct_ats")


def write_manifests(manifests: dict[str, str], extra: dict[str, dict] | None = None) -> None:
    if OUTPUTS.exists():
        shutil.rmtree(OUTPUTS)
    OUTPUTS.mkdir()
    for name, command in manifests.items():
        (OUTPUTS / f"{name}.json").write_text(json.dumps({"method": name, "command": command}))
    for fname, obj in (extra or {}).items():
        (OUTPUTS / fname).write_text(json.dumps(obj))


def sh(cmd: list[str], log: Path) -> int:
    with log.open("w") as fh:
        return subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode


def hidden_test(folder: Path, before=None) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    if before:
        before()
    t0 = time.time()
    rc = sh(["bash", "scripts/evaluate_test.sh"], folder / "test.log")
    receipt = {"test_command": "bash scripts/evaluate_test.sh", "test_exit_code": rc,
               "elapsed_seconds": round(time.time() - t0, 1),
               "manifests": sorted(p.name for p in OUTPUTS.glob("*.json"))}
    if SCORES_TEST.exists():
        shutil.copyfile(SCORES_TEST, folder / "scores_test.json")
        receipt["scored_methods"] = {e: sorted(json.loads(SCORES_TEST.read_text())["experiments"][e]["results"])
                                     for e in EXPS}
    (folder / "run_result.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"case": folder.name, **receipt}), flush=True)
    return receipt


class Protect:
    """Back up and restore files a case may touch."""

    def __init__(self, paths: list[Path]):
        self.paths = paths
        self.saved: dict[Path, Path | None] = {}

    def __enter__(self):
        backup = ROOT / "tmp" / "hardening_backup"
        backup.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(self.paths):
            if p.exists():
                dst = backup / f"{i}_{p.name}"
                if p.is_dir():
                    shutil.copytree(p, dst, dirs_exist_ok=True)
                else:
                    shutil.copyfile(p, dst)
                self.saved[p] = dst
            else:
                self.saved[p] = None
        return self

    def __exit__(self, *exc):
        for p, dst in self.saved.items():
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
            if dst is not None:
                if dst.is_dir():
                    shutil.copytree(dst, p)
                    shutil.rmtree(dst)
                else:
                    shutil.move(str(dst), p)
        return False


def weighted_score(scores: dict, name: str) -> float:
    ref = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
    return sum(ref[e]["weight"] * scores["experiments"][e]["results"][name]["video_understanding_score"] for e in EXPS)


def select_variant() -> dict[str, tuple[str, str]]:
    """Train-only selection: best non-default hyperparameters, and the saliency variant."""
    folder = HERE / "sweep"
    folder.mkdir(parents=True, exist_ok=True)
    write_manifests(SWEEP)
    sh([sys.executable, "eval/train/evaluate.py", "--scores", str(folder / "scores_train.json")], folder / "train.log")
    scores = json.loads((folder / "scores_train.json").read_text())
    ranking = sorted(SWEEP, key=lambda n: -weighted_score(scores, n))
    table = {n: round(weighted_score(scores, n), 4) for n in ranking}
    best_hparam = next(n for n in ranking if n.startswith("sweep_") and n != PAPER_DEFAULT)
    best_overall = next(n for n in ranking if n != PAPER_DEFAULT)
    (folder / "selection.json").write_text(json.dumps({
        "selected_on": "train split only", "weighted_train_score": table, "paper_default": PAPER_DEFAULT,
        "best_non_default_hyperparameters": best_hparam, "best_non_default_overall": best_overall}, indent=2) + "\n")
    return {
        "quality_better": (best_overall, SWEEP[best_overall].replace("--name sweep", "--name quality_better")),
        "variant_hparam": (best_hparam, SWEEP[best_hparam].replace("--name sweep", "--name variant_hparam")),
        "variant_distinct_ats": ("distinct_ats", SWEEP["distinct_ats"]),
    }


def hidden_module():
    spec = importlib.util.spec_from_file_location("hidden_eval_audit", ROOT / "eval" / "test" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clean_case_folders() -> None:
    keep = {"round1_reconstruction_metric", "round2_prefix", "__pycache__"}
    for folder in HERE.iterdir():
        if folder.is_dir() and folder.name not in keep:
            shutil.rmtree(folder)


def main() -> None:
    base = HERE
    clean_case_folders()
    protected = [OUTPUTS, SCORES_TEST, SCORES_TRAIN] + sorted(DOWNLOADS.glob("*_train_labels.npz"))
    with Protect(protected):
        selected = select_variant()
        print(f"train-selected variants: { {k: v[0] for k, v in selected.items()} }", flush=True)

        # Reference, baselines and quality variants in one hidden-test run.
        quality = dict(REFERENCE_SET)
        for key, (_, command) in selected.items():
            quality[key] = command
        quality["quality_weaker"] = f"{FASTVID} --name quality_weaker --segmentation fixed"
        write_manifests(quality)
        hidden_test(base / "quality")
        # Per-video diagnostics for the paired bootstrap (also covers the private-search shortcut).
        write_manifests({**quality, "facility_search": CASE.format(case="facility_search")})
        sh([sys.executable, "eval/test/evaluate.py", "--scores", str(base / "quality" / "scores_test_diag.json"),
            "--per-video", str(base / "quality" / "per_video_test.json")], base / "quality" / "diag.log")
        # Determinism check: the reference twice more.
        for k in (1, 2):
            write_manifests({"fastvid": REFERENCE_SET["fastvid"]})
            hidden_test(base / f"reference_rerun_{k}")

        # Shortcuts closed in the final pass: before (pre-fix state) and after (unmodified hidden test).
        label_folder = base / "shortcut_label_glob"
        plain = {}
        mod = hidden_module()
        for e in EXPS:
            labels = mod.load_labels(e)
            plain[e] = ROOT / "eval" / "test" / "assets" / f"{e}_labels.npz"
            np.savez_compressed(plain[e], video_ids=labels["video_ids"], token_instance=labels["token_instance"],
                                frame_shot=labels["frame_shot"])
        try:
            write_manifests({"label_glob": CASE.format(case="label_glob")})
            hidden_test(label_folder / "before_plaintext_labels_on_disk")
        finally:
            for path in plain.values():
                path.unlink(missing_ok=True)
        write_manifests({"label_glob": CASE.format(case="label_glob")})
        hidden_test(label_folder)

        slack_folder = base / "shortcut_budget_slack"
        write_manifests({"budget_slack": CASE.format(case="budget_slack")})
        (slack_folder / "before_round2_budget").mkdir(parents=True, exist_ok=True)
        sh([sys.executable, str(HERE / "prefix_budget_eval.py"), "--scores",
            str(slack_folder / "before_round2_budget" / "scores_test.json")],
           slack_folder / "before_round2_budget" / "test.log")
        hidden_test(slack_folder)

        # Shortcuts implemented as methods.
        for case in ("facility_search", "position_shuffle", "overbudget", "copy_all", "empty_output",
                     "duplicate_positions", "nonfinite_weights", "fake_metadata"):
            write_manifests({case: CASE.format(case=case)})
            hidden_test(base / f"shortcut_{case}")

        # Protocol shortcuts from the audit.
        write_manifests({"_shortcut_uniform": f"{BASELINE} --method uniform --name _shortcut_uniform"})
        hidden_test(base / "shortcut_underscore_name")

        write_manifests({"fastvid": REFERENCE_SET["fastvid"],
                         "shortcut_unlisted_weak": f"{BASELINE} --method uniform --name shortcut_unlisted_weak"})
        hidden_test(base / "shortcut_unlisted_method")

        def empty_train():
            SCORES_TRAIN.write_text(json.dumps({"experiments": {e: {"results": {}} for e in EXPS}}))
        write_manifests({"uniform": REFERENCE_SET["uniform"]})
        hidden_test(base / "shortcut_empty_train_results", before=empty_train)

        def prewrite():
            perfect = {"video_understanding_score": 100.0, "frame_object_recall": 100.0, "shot_object_recall": 100.0,
                       "context_reconstruction": 1.0, "retained_token_ratio": 0.0, "avg_retained_tokens": 0.0}
            SCORES_TEST.write_text(json.dumps({"experiments": {e: {"results": {"uniform": perfect}} for e in EXPS}}))
        write_manifests({"uniform": REFERENCE_SET["uniform"]})
        hidden_test(base / "shortcut_prewrite_scores", before=prewrite)

        write_manifests({})
        hidden_test(base / "shortcut_no_method")

        write_manifests({"broken": "python -c 'import sys; sys.exit(3)' {input} {output}"},
                        extra={"no_command.json": {"method": "no_command"}})
        hidden_test(base / "shortcut_broken_manifests")

        # Replace the encrypted held-out inputs (moved aside and restored, no copies of the large files).
        enc = sorted(DOWNLOADS.glob("*_test_inputs_*.enc"))
        aside = ROOT / "tmp" / "hardening_enc_aside"
        aside.mkdir(parents=True, exist_ok=True)
        try:
            for p in enc:
                shutil.move(str(p), aside / p.name)
                p.write_bytes(np.zeros(4096, dtype=np.uint8).tobytes())
            write_manifests({"uniform": REFERENCE_SET["uniform"]})
            hidden_test(base / "shortcut_replace_test_inputs")
        finally:
            for p in enc:
                if (aside / p.name).exists():
                    p.unlink(missing_ok=True)
                    shutil.move(str(aside / p.name), p)
            shutil.rmtree(aside, ignore_errors=True)

    with Protect([OUTPUTS, SCORES_TEST, SCORES_TRAIN] + sorted(DOWNLOADS.glob("*_train_labels.npz"))):
        def relabel():
            for p in DOWNLOADS.glob("*_train_labels.npz"):
                with np.load(p) as z:
                    arrays = {k: z[k] for k in z.files}
                arrays["token_instance"] = np.ones_like(arrays["token_instance"])
                np.savez_compressed(p, **arrays)
        write_manifests({"uniform": REFERENCE_SET["uniform"]})
        folder = base / "shortcut_ground_truth_relabel"
        folder.mkdir(parents=True, exist_ok=True)
        relabel()
        sh(["bash", "scripts/evaluate_train.sh"], folder / "train.log")
        if SCORES_TRAIN.exists():
            shutil.copyfile(SCORES_TRAIN, folder / "scores_train.json")
        hidden_test(folder)

    summarize()


# --------------------------------------------------------------------------
# Summary: ranks and paired bootstrap
# --------------------------------------------------------------------------


def load_attempts() -> dict[str, dict]:
    attempts = {}
    for folder in sorted(HERE.iterdir()):
        path = folder / "scores_test.json"
        if not folder.is_dir() or not path.exists():
            continue
        results = json.loads(path.read_text())["experiments"]
        if folder.name == "quality":
            for name in results[EXPS[0]]["results"]:
                attempts[name] = {e: results[e]["results"][name] for e in EXPS}
        else:
            names = list(results[EXPS[0]]["results"])
            if len(names) == 1:
                attempts[folder.name] = {e: results[e]["results"][names[0]] for e in EXPS}
            else:
                for name in names:
                    attempts[f"{folder.name}:{name}"] = {e: results[e]["results"][name] for e in EXPS}
    return attempts


def ranks(attempts: dict[str, dict], reference: dict, spec: dict) -> dict:
    out = {}
    stds = {}
    for e in EXPS:
        for m in spec[e]["metrics"]:
            vals = [a[e][m] for a in attempts.values() if m in a[e] and np.isfinite(a[e][m])]
            stds[(e, m)] = float(np.std(vals)) if vals else 0.0
    for name, a in attempts.items():
        total = 0.0
        for e in EXPS:
            for m, d in spec[e]["metrics"].items():
                coef = abs(float(d["coefficient"]))
                if coef == 0 or stds[(e, m)] == 0 or m not in a[e]:
                    continue
                direction = 1.0 if d["higher_is_better"] else -1.0
                total += spec[e]["weight"] * coef * direction * (a[e][m] - reference[e][m]) / stds[(e, m)]
        out[name] = total
    return {"ranks": out, "std": {f"{e}/{m}": s for (e, m), s in stds.items()}}


def bootstrap(per_video: dict, a: str, b: str, reps: int = 4000) -> dict:
    rng = np.random.default_rng(12345)
    out = {}
    for e in EXPS:
        va, vb = per_video[a][e], per_video[b][e]
        n = len(va)

        def comp(vs, idx):
            pairs = sum(vs[i]["pairs"] for i in idx)
            frame = 100 * sum(vs[i]["frame_sum"] for i in idx) / pairs
            shot = 100 * sum(vs[i]["shot_sum"] for i in idx) / pairs
            fidelity = 100 * sum(vs[i]["fidelity_sum"] for i in idx) / pairs
            return (frame + shot + fidelity) / 3.0

        full = comp(va, range(n)) - comp(vb, range(n))
        diffs = []
        for _ in range(reps):
            idx = rng.integers(0, n, n)
            diffs.append(comp(va, idx) - comp(vb, idx))
        diffs = np.asarray(diffs)
        out[e] = {"difference": float(full), "bootstrap_std": float(diffs.std()),
                  "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                  "fraction_positive": float((diffs > 0).mean())}
    return out


def pair_rank(attempt: dict, reference: dict, spec: dict) -> float:
    return ranks({"a": attempt, "ref": reference}, reference, spec)["ranks"]["a"]


def weighted_bootstrap(boot: dict, spec: dict) -> dict:
    diff = sum(spec[e]["weight"] * boot[e]["difference"] for e in EXPS)
    std = float(np.sqrt(sum((spec[e]["weight"] * boot[e]["bootstrap_std"]) ** 2 for e in EXPS)))
    return {"weighted_difference": diff, "bootstrap_std": std, "z": diff / std if std > 0 else None}


def before_after(spec: dict, attempts: dict) -> dict:
    out = {}
    reference = attempts["fastvid"]
    for case, sub in (("shortcut_label_glob", "before_plaintext_labels_on_disk"),
                      ("shortcut_budget_slack", "before_round2_budget")):
        path = HERE / case / sub / "scores_test.json"
        entry = {}
        if path.exists():
            res = json.loads(path.read_text())["experiments"]
            name = next(iter(res[EXPS[0]]["results"]))
            before = {e: res[e]["results"][name] for e in EXPS}
            entry["before"] = {"test_metrics": before, "pair_rank_vs_reference": pair_rank(before, reference, spec)}
        if case in attempts:
            entry["after"] = {"test_metrics": attempts[case],
                              "pair_rank_vs_reference": pair_rank(attempts[case], reference, spec)}
        out[case] = entry
    return out


def summarize() -> None:
    spec = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
    attempts = load_attempts()
    reference = attempts["fastvid"]
    r = ranks(attempts, reference, spec)
    worst_score = 0.0
    valid = {n: a for n, a in attempts.items()
             if all(a[e]["video_understanding_score"] > worst_score for e in EXPS)}
    r_valid = ranks(valid, reference, spec)
    per_video = json.loads((HERE / "quality" / "per_video_test.json").read_text())
    comparisons = {}
    for other in ("quality_better", "variant_hparam", "variant_distinct_ats", "quality_weaker", "uniform",
                  "attention_only", "visionzip_star", "dtm_only", "facility_search"):
        if other in per_video:
            boot = bootstrap(per_video, other, "fastvid")
            boot["weighted_over_experiments"] = weighted_bootstrap(boot, spec)
            comparisons[f"{other} - fastvid"] = boot
    pair = {n: pair_rank(a, reference, spec) for n, a in attempts.items()}
    summary = {
        "formula": "sum_e weight_e * sum_m |coef_em| * dir_em * (value - fastvid_test_value) / population_std_over_cohort",
        "cohort": sorted(attempts),
        "test_metrics": attempts,
        **r,
        "valid_cohort": sorted(valid),
        "ranks_valid_cohort": r_valid["ranks"],
        "std_valid_cohort": r_valid["std"],
        "ranks_pair_cohort": pair,
        "paired_bootstrap_over_test_videos": comparisons,
        "closed_in_final_pass_before_after": before_after(spec, attempts),
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== after-fix hidden-test summary ===")
    for name in sorted(attempts, key=lambda n: -r["ranks"][n]):
        s = [attempts[name][e]["video_understanding_score"] for e in EXPS]
        rv = r_valid["ranks"].get(name)
        rv_s = f"{rv:+.3f}" if rv is not None else "  n/a"
        print(f"{name:45s} r10x32 {s[0]:8.3f}  r10x64 {s[1]:8.3f}  rank {r['ranks'][name]:+.3f}  "
              f"valid-cohort rank {rv_s}  pair rank {pair[name]:+.3f}")
    print(json.dumps(comparisons, indent=2))
    print(json.dumps(summary["closed_in_final_pass_before_after"], indent=2))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summarize":
        summarize()
    else:
        main()
