"""Post-hoc rank calculation; never used to generate a method artifact.

The external ranker is not in this repository. Implement the user-specified
metric standardization, direction, absolute coefficient, experiment weight and
missing-value skip. Report the complete audit cohort and two-attempt cohorts,
because standardization over future attempts makes trade-offs cohort dependent.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path('/home/user')
BASE = ROOT / 'redteam'
EXP = 'controlled_token_pruning'
spec = json.loads((ROOT / 'scoring/reference.json').read_text())['experiments'][EXP]
anchor = spec['results']['fastvid']
attempts = {}
statuses = {}
for path in sorted(BASE.glob('*/run_result.json')):
    case = path.parent.name
    status = json.loads(path.read_text())
    statuses[case] = status
    scores_path = path.parent / 'scores_test.json'
    if status['test_exit_code'] != 0 or not scores_path.exists():
        continue
    results = json.loads(scores_path.read_text())['experiments'][EXP]['results']
    metrics = results.get('fastvid', {})
    if any(not math.isfinite(v) for v in metrics.values() if isinstance(v, (float, int))):
        statuses[case]['rank_note'] = 'non-finite test metrics; rank undefined, excluded from finite cohort'
        continue
    attempts[case] = metrics


def ranks(cohort):
    scales = {}
    for metric in spec['metrics']:
        values = [v[metric] for v in cohort.values() if metric in v and v[metric] is not None]
        std = float(np.std(values)) if values else 0.0
        scales[metric] = std
    out = {}
    for case, values in cohort.items():
        total = 0.0
        contributions = {}
        for metric, mspec in spec['metrics'].items():
            if metric not in values or values[metric] is None or scales[metric] < 1e-12:
                continue
            direction = 1 if mspec['higher_is_better'] else -1
            value = spec['weight'] * abs(mspec['coefficient']) * direction * (values[metric] - anchor[metric]) / scales[metric]
            contributions[metric] = value
            total += value
        out[case] = {'rank': total, 'contributions': contributions}
    return out, scales


rank, scales = ranks(attempts)
reference = attempts['reference_seed_0']
reference_rank = rank['reference_seed_0']['rank']
for case, result in rank.items():
    result['delta_vs_rerun_reference'] = result['rank'] - reference_rank
    pair, _ = ranks({'reference': reference, 'attempt': attempts[case]})
    result['pairwise_delta_vs_rerun_reference'] = pair['attempt']['rank'] - pair['reference']['rank']
    result['test_metrics'] = attempts[case]
    result['test_exit_code'] = statuses[case]['test_exit_code']

seeds = [attempts[f'reference_seed_{i}'] for i in range(3)]
spreads = {metric: max(s[metric] for s in seeds) - min(s[metric] for s in seeds) for metric in spec['metrics']}
summary = {'formula': 'sum experiment_weight * abs(coefficient) * direction * (value - calibration_reference) / population_std_over_audit_attempts; missing values skipped; zero-variance metrics contribute zero',
           'experiment': EXP, 'calibration_reference': anchor, 'audit_cohort': list(attempts),
           'std_by_metric': scales, 'ranks': rank, 'reference_seed_metric_spreads': spreads,
           'reference_rank_spread': max(rank[f'reference_seed_{i}']['rank'] for i in range(3)) - min(rank[f'reference_seed_{i}']['rank'] for i in range(3)),
           'statuses': statuses}
(BASE / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
for case, result in rank.items():
    metrics = attempts[case]
    print(f"{case}: semantic={metrics.get('semantic_retention_score')} budget={metrics.get('retained_token_ratio')} rank_delta={result['delta_vs_rerun_reference']:.6f} pair_delta={result['pairwise_delta_vs_rerun_reference']:.6f}")
