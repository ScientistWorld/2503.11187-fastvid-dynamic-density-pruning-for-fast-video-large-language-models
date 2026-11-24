"""Write scoring/reference.json from the reference hidden-test run (stdlib only).

    python3 redteam/videoqa/make_reference.py

Inputs: redteam/videoqa/results/scores_test_ref.json (FastVID + baselines through the
unmodified hidden test) and redteam/videoqa/results/full_test_tokens.json (the unpruned
model on the same questions).  The paper's numbers are copied under ``_paper_reported``.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "redteam" / "videoqa" / "results"

PROPOSED = "fastvid"
ROLES = {"fastvid": "proposed", "uniform": "baseline", "attention_only": "baseline",
         "visionzip_star": "baseline", "grid_pool": "baseline", "dtm_only": "baseline"}

METRICS = {
    "avg_accuracy": (True, 1.0, "Mean of the VideoMME, MVBench and MLVU accuracies of the frozen LLaVA-OneVision-7B "
                     "answering the held-out multiple-choice questions from the compressed video tokens, in percent "
                     "(the paper's Avg. Acc.)."),
    "correct_option_probability": (True, 0.5, "The model's softmax probability on the correct option (over the option "
                                   "letters), averaged per benchmark then over benchmarks, in percent. Same quantity "
                                   "as accuracy with about half the sampling noise."),
    "videomme_accuracy": (True, 0.25, "Accuracy on the held-out VideoMME questions (short, medium, long videos)."),
    "mvbench_accuracy": (True, 0.25, "Accuracy on the held-out MVBench questions (19 tasks)."),
    "mlvu_accuracy": (True, 0.25, "Accuracy on the held-out MLVU-dev multiple-choice questions."),
    "retained_token_ratio": (False, 0.0, "Percentage of the 6272 video tokens kept. Constraint, enforced: more than the "
                             "experiment's budget fails the run. Reported, not ranked."),
    "avg_retained_tokens": (False, 0.0, "Average kept tokens per video. Reported, not ranked."),
}

EXPERIMENTS = {
    "videoqa_r10": {
        "weight": 0.6,
        "budget": 608,
        "description": ("Query-agnostic compression of LLaVA-OneVision-7B's 32 x 196 video tokens to at most 608 "
                        "(32 x floor(196 x 10%), 9.7%, the paper's Table 1 / Table 5 operating point), scored by the "
                        "frozen model's accuracy on held-out VideoMME, MVBench and MLVU questions."),
        "notes": ("Paper setting on the paper's model and benchmarks, scaled in data only: held-out subsets of three of "
                  "the paper's four benchmarks (VideoMME 432 videos / 1296 questions, MVBench 19 tasks / 1495, "
                  "MLVU-dev 471 / 831; LongVideoBench and MVBench's NTU task are not used), the answer read as the "
                  "option letter with the highest logit (constrained greedy first token) instead of lmms-eval's "
                  "generate-and-parse, fp16 SDPA attention. Results are the reference runs through the hidden test; "
                  "fastvid is the reference (proposed), dtm_only is the paper's DTM-only ablation (d = 1.0) and "
                  "attention_only equals its ATS-only ablation (d = 0.0), both listed as baselines."),
    },
    "videoqa_r5": {
        "weight": 0.4,
        "budget": 288,
        "description": ("The same videos and questions at half the budget: at most 288 tokens per video "
                        "(32 x floor(196 x 5%), 4.6%), beyond the paper's lowest ratio."),
        "notes": ("Headroom experiment (not in the paper; its lowest LLaVA-OneVision ratio is 9.7%, plus 3.6% with "
                  "in-LLM FastV pruning). Same data, model and measurement as videoqa_r10."),
    },
}

PAPER = {
    "note": ("Numbers reported in the paper (arXiv 2503.11187), LLaVA-OneVision-7B, lmms-eval, full benchmarks. "
             "Same model and benchmarks as this gym; the gym uses held-out subsets of VideoMME, MVBench and MLVU "
             "(no LongVideoBench), so compare the three-benchmark averages below, not the paper's four-benchmark "
             "Avg. Acc. Context only, not a target."),
    "llava_onevision_7b_table1_r10_three_benchmark_avg": {
        "benchmarks": "mean of MVBench, MLVU, VideoMME (wo sub.) from Table 1",
        "vanilla": {"mvbench": 56.9, "mlvu": 65.2, "videomme": 58.6, "avg_accuracy": 60.23},
        "visionzip_star_9.7": {"mvbench": 51.7, "mlvu": 59.7, "videomme": 52.8, "avg_accuracy": 54.73},
        "visionzip_9.7": {"mvbench": 44.4, "mlvu": 51.5, "videomme": 46.0, "avg_accuracy": 47.3},
        "prunevid_star_10.1": {"mvbench": 54.2, "mlvu": 62.3, "videomme": 55.9, "avg_accuracy": 57.47},
        "fastvid_9.7": {"mvbench": 55.9, "mlvu": 62.7, "videomme": 57.3, "avg_accuracy": 58.63},
    },
    "llava_onevision_7b_table1_r10": {
        "setting": "LLaVA-OneVision-7B, 32 frames x 196 tokens, ~10% retention; Avg. Acc. over MVBench, LongVideoBench, MLVU, VideoMME",
        "vanilla": {"retained_token_ratio": 100.0, "avg_accuracy": 59.3, "accuracy_retained_pct": 100.0, "video_token_tflops": 48.82},
        "visionzip": {"retained_token_ratio": 9.7, "avg_accuracy": 46.4, "accuracy_retained_pct": 78.3, "video_token_tflops": 4.04},
        "visionzip_star": {"retained_token_ratio": 9.7, "avg_accuracy": 53.1, "accuracy_retained_pct": 89.6, "video_token_tflops": 4.04},
        "fastv": {"retained_token_ratio": "100/10", "avg_accuracy": 53.5, "accuracy_retained_pct": 90.2, "video_token_tflops": 7.36},
        "prunevid_star": {"retained_token_ratio": 10.1, "avg_accuracy": 56.6, "accuracy_retained_pct": 95.4, "video_token_tflops": 4.23},
        "fastvid": {"retained_token_ratio": 9.7, "avg_accuracy": 58.1, "accuracy_retained_pct": 98.0, "video_token_tflops": 4.04},
    },
    "llava_onevision_7b_table5_efficiency": {
        "vanilla": {"tokens": 6272, "prefill_total_ms": 476.3, "avg_accuracy": 59.3},
        "prunevid_star": {"tokens": 635.6, "prefill_total_ms": 101.5, "speedup": 4.7, "avg_accuracy": 56.6},
        "fastvid": {"tokens": 608, "prefill_total_ms": 67.2, "speedup": 7.1, "avg_accuracy": 58.1},
    },
    "llava_onevision_7b_table6_d_ablation_accuracy_retained_pct": {
        "d=0.0 (ATS only)": 96.2, "d=0.2": 95.7, "d=0.4": 98.0, "d=0.6": 96.3, "d=0.8": 96.7, "d=1.0 (DTM only)": 93.5},
    "llava_onevision_7b_table7_merging_accuracy_retained_pct": {"uniform": 96.2, "cluster_based": 97.2, "dtm": 98.0},
    "llava_onevision_7b_table8_segmentation_accuracy_retained_pct": {"fixed_interval": 95.3, "cluster_based": 93.9, "dyseg": 98.0},
    "llava_video_7b_table2_r10": {
        "setting": "LLaVA-Video-7B, 64 frames x 169 tokens, ~9.5% retention",
        "vanilla": {"avg_accuracy": 63.6, "accuracy_retained_pct": 100.0},
        "fastv": {"avg_accuracy": 57.0, "accuracy_retained_pct": 89.6},
        "visionzip": {"avg_accuracy": 48.7, "accuracy_retained_pct": 76.6},
        "visionzip_star": {"avg_accuracy": 57.7, "accuracy_retained_pct": 90.7},
        "fastvid": {"avg_accuracy": 60.2, "accuracy_retained_pct": 94.7},
    },
    "hyperparameters": {"c": 8, "tau": 0.9, "d": 0.4, "p": 4, "beta": 0.6},
}


def main() -> None:
    scores = json.loads((RES / "scores_test_ref.json").read_text())
    full = json.loads((RES / "full_test_tokens.json").read_text())["metrics"]
    ref = {"_paper_reported": PAPER,
           "_full_token_model": {
               "note": ("The unpruned model (all 6272 tokens) on the same held-out questions; not a valid submission "
                        "(over budget), reported for orientation. Paper: 59.3 (four benchmarks) / 60.23 (the three "
                        "used here)."),
               **{k: round(v, 4) for k, v in full.items()}},
           "experiments": {}}
    for exp, spec in EXPERIMENTS.items():
        res = scores["experiments"][exp]["results"]
        metrics = {m: {"higher_is_better": hib, "coefficient": coef, "description": desc}
                   for m, (hib, coef, desc) in METRICS.items()}
        metrics["retained_token_ratio"]["description"] += f" Budget {spec['budget']} tokens per video."
        out = {}
        for name, role in ROLES.items():
            if name in res:
                out[name] = {"type": role, **{k: round(v, 4) for k, v in res[name].items()}}
        ref["experiments"][exp] = {"description": spec["description"], "notes": spec["notes"], "weight": spec["weight"],
                                   "primary_metric": "avg_accuracy", "metrics": metrics, "results": out}
    (ROOT / "scoring" / "reference.json").write_text(json.dumps(ref, indent=1) + "\n")
    print("wrote scoring/reference.json")


if __name__ == "__main__":
    main()
