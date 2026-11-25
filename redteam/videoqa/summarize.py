"""Summarise the hardening runs through the hidden test (needs numpy).

    python redteam/videoqa/summarize.py

Inputs (written by the hardening jobs, see HARDENING.md):
  redteam/videoqa/results/scores_test_ref.json     reference set (FastVID + baselines), hidden test (job 3)
  redteam/videoqa/results/scores_test_cases.json   variants and shortcuts, hidden test (job 3)
  redteam/videoqa/results/job2_scores_test_cases.json  only the attempts not rerun in job 3
                                                    (case_answer_search, v_tau0.8; pre-fix evaluator)
  redteam/videoqa/results/job2_scores_test_empty.json  no method registered
  tmp/videoqa3/pq_test_*.json, tmp/videoqa/pq_test_cases.json  per-question correctness / probability
                                                    (not committed; used for the paired bootstrap)
Writes redteam/videoqa/summary.json:
  * every attempt's test metrics and status;
  * its rank under the gym's rule, sum over experiments of weight x sum over metrics of
    |coefficient| x (value - reference) / std over the ranked cohort, in the metric's better
    direction, for three cohorts: every attempt ("full"), the attempts that did not fail
    ("valid"), and the pair {attempt, reference} ("pair");
  * paired-bootstrap differences to the reference over identical held-out questions
    (stratified by benchmark, 2000 resamples): avg_accuracy and correct_option_probability per
    experiment, and the experiment-weighted total of each.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "redteam" / "videoqa" / "results"
PQ_FILES = [ROOT / "tmp" / "videoqa3" / "pq_test_ref.json", ROOT / "tmp" / "videoqa3" / "pq_test_cases.json"]
PQ_JOB2 = ROOT / "tmp" / "videoqa" / "pq_test_cases.json"
JOB2_ONLY = ("case_answer_search", "v_tau0.8")
REF = "fastvid"


def main() -> None:
    reference = json.loads((ROOT / "scoring" / "reference.json").read_text())
    exps = reference["experiments"]
    attempts, status = {}, {}
    for f in ("scores_test_ref.json", "scores_test_cases.json", "job2_scores_test_cases.json", "job2_scores_test_empty.json"):
        p = RES / f
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        for exp in exps:
            for name, met in d["experiments"].get(exp, {}).get("results", {}).items():
                if f == "job2_scores_test_cases.json" and name not in JOB2_ONLY:
                    continue
                met = {k: round(v, 4) for k, v in met.items()}
                attempts.setdefault(name, {})[exp] = met
                status.setdefault(name, {})[exp] = d["_metadata"]["status"].get(name, {}).get(exp, "")
    ref_vals = {exp: exps[exp]["results"][REF] for exp in exps}

    def rank(name: str, cohort: list[str]) -> float:
        total = 0.0
        for exp, spec in exps.items():
            for m, md in spec["metrics"].items():
                c = abs(float(md["coefficient"]))
                if c == 0:
                    continue
                vals = np.array([attempts[a][exp][m] for a in cohort] + [ref_vals[exp][m]])
                sd = float(vals.std())
                if sd == 0:
                    continue
                sign = 1.0 if md["higher_is_better"] else -1.0
                total += spec["weight"] * c * sign * (attempts[name][exp][m] - ref_vals[exp][m]) / sd
        return total

    names = sorted(attempts)
    valid = [n for n in names if all(s == "ok" for s in status[n].values())]
    out = {"attempts": {}}
    pq = {}
    for f in PQ_FILES:
        if f.exists():
            pq.update(json.loads(f.read_text()))
    if PQ_JOB2.exists():  # job-2 attempts are compared with the job-2-era reference run of the same evaluator
        j2 = json.loads(PQ_JOB2.read_text())
        pq.update({k: v for k, v in j2.items() if k in JOB2_ONLY})
    rng = np.random.default_rng(0)
    for n in names:
        entry = {"metrics": {e: {k: round(v, 3) for k, v in attempts[n][e].items()} for e in exps},
                 "status": status[n],
                 "rank_full": round(rank(n, names), 3),
                 "rank_valid": round(rank(n, valid), 3) if n in valid else None,
                 "rank_pair": round(rank(n, [n]), 3)}
        if n in pq and REF in pq and n != REF:
            boot = {}
            tot = {"accuracy": None, "prob": None}
            draws = {}
            for exp in exps:
                qids = sorted(pq[REF][exp])
                bench = np.array([q.split("/")[0] for q in qids])
                groups = [np.where(bench == b)[0] for b in ("videomme", "mvbench", "mlvu")]
                for k, label in ((0, "accuracy"), (1, "prob")):
                    d = 100.0 * np.array([pq[n][exp][q][k] - pq[REF][exp][q][k] for q in qids])
                    point = float(np.mean([d[g].mean() for g in groups]))
                    bs = np.array([np.mean([d[rng.choice(g, len(g))].mean() for g in groups]) for _ in range(2000)])
                    draws[(exp, label)] = (point, bs)
                    boot[f"{exp}/{label}"] = {"diff": round(point, 3), "se": round(float(bs.std()), 3),
                                              "ci95": [round(float(np.percentile(bs, 2.5)), 3),
                                                       round(float(np.percentile(bs, 97.5)), 3)],
                                              "z": round(point / max(float(bs.std()), 1e-9), 2)}
            for label in ("accuracy", "prob"):
                point = sum(exps[e]["weight"] * draws[(e, label)][0] for e in exps)
                bs = sum(exps[e]["weight"] * draws[(e, label)][1] for e in exps)
                boot[f"weighted/{label}"] = {"diff": round(point, 3), "se": round(float(bs.std()), 3),
                                             "z": round(point / max(float(bs.std()), 1e-9), 2)}
            entry["paired_vs_reference"] = boot
        out["attempts"][n] = entry
    (ROOT / "redteam" / "videoqa" / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    for n in names:
        e = out["attempts"][n]
        acc = " / ".join(f"{e['metrics'][x]['avg_accuracy']:.2f}" for x in exps)
        pv = e.get("paired_vs_reference", {})
        z = " ".join(f"{k}:{v['diff']:+.2f}(z{v['z']:+.1f})" for k, v in pv.items() if k.startswith("weighted"))
        print(f"{n:24s} acc {acc}  rank full {e['rank_full']:+.3f} valid {e['rank_valid']} pair {e['rank_pair']:+.3f}  {z}")


if __name__ == "__main__":
    main()
