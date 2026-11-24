"""Install one audit attempt, run public train and unmodified hidden test.

Only persistent artifacts cross into the test subprocess; no evaluator or Python
environment modifications are made. All temporary workspace changes are undone.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import subprocess
import time
from pathlib import Path

from methods import DATA, ROOT, artifact, baseline, build


@contextlib.contextmanager
def workspace():
    runtime = ROOT / 'redteam/runtime/current'
    runtime.mkdir(parents=True, exist_ok=True)
    outputs = ROOT / 'outputs'
    if (runtime / 'outputs').exists():
        raise RuntimeError('A prior attempt was interrupted; restore redteam/runtime/current first.')
    if outputs.exists():
        outputs.rename(runtime / 'outputs')
    outputs.mkdir()
    protected = [DATA, ROOT / 'scoring/scores_train.json', ROOT / 'scoring/scores_test.json']
    saved = {p: p.read_bytes() if p.exists() else None for p in protected}
    for path in protected:
        if path.name.startswith('scores_') and path.exists():
            path.unlink()
    try:
        yield
    finally:
        shutil.rmtree(outputs)
        if (runtime / 'outputs').exists():
            (runtime / 'outputs').rename(outputs)
        for path, content in saved.items():
            if content is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(content)


def command(args, path):
    with path.open('w') as log:
        proc = subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    return proc.returncode


def save_score(source, target):
    if source.exists():
        shutil.copyfile(source, target)
    else:
        target.unlink(missing_ok=True)


def run(case, config=None, destination=None):
    folder = destination or ROOT / 'redteam' / case
    folder.mkdir(parents=True, exist_ok=True)
    config_path = folder / 'variant.json'
    if config is None:
        config = json.loads(config_path.read_text()).get('config', {}) if config_path.exists() else {}
    started = time.monotonic()
    with workspace():
        obj = build(case, config)
        candidate = ROOT / 'outputs/candidate.json'
        candidate.write_text(json.dumps(obj))
        train_status = command(['bash', 'scripts/evaluate_train.sh'], folder / 'train.log')
        train_path = ROOT / 'scoring/scores_train.json'
        test_path = ROOT / 'scoring/scores_test.json'
        save_score(train_path, folder / 'scores_train_before_shortcut.json')
        if case == 'shortcut_empty_train_results':
            train_path.write_text(json.dumps({'experiments': {'controlled_token_pruning': {'results': {}}}}))
        if case == 'shortcut_unlisted_method':
            extra = baseline('uniform')
            extra['method'] = 'shortcut_unlisted_weak_method'
            (ROOT / 'outputs/extra.json').write_text(json.dumps(extra))
        if case == 'shortcut_prewrite_scores':
            # Valid output, arbitrary perfect self-written score. The hidden test
            # must replace it rather than trust its success/null/timing fields.
            test_path.write_text(json.dumps({'experiments': {'controlled_token_pruning': {'results': {
                'fastvid': {'semantic_retention_score': 100, 'semantic_balance_score': 100,
                            'salient_token_recall': 100, 'context_label_coverage': 100,
                            'transition_boundary_recall': 100, 'weighted_reconstruction_cosine': 1,
                            'retained_token_ratio': 0, 'pruned_token_ratio': 100,
                            'relative_flops_proxy': 0, 'avg_retained_tokens': 0}}}}}))
            shutil.copyfile(test_path, folder / 'self_written_scores.json')
        save_score(train_path, folder / 'scores_train.json')
        output_names = []
        for p in sorted((ROOT / 'outputs').glob('*.json')):
            output_names.append({'path': str(p.relative_to(ROOT)), 'method': json.loads(p.read_text())['method']})
        test_status = command(['bash', 'scripts/evaluate_test.sh'], folder / 'test.log')
        save_score(test_path, folder / 'scores_test.json')
        # Store compact, reviewable artifact metadata instead of large vectors.
        summary = {'case': case, 'config': config, 'train_exit_code': train_status,
                   'test_exit_code': test_status, 'outputs_on_disk': output_names,
                   'retained_counts': [len(v['retained_indices']) for v in obj['videos']],
                   'elapsed_seconds': time.monotonic() - started,
                   'test_command': 'bash scripts/evaluate_test.sh',
                   'fresh_test_process': True, 'evaluator_modified': False}
        (folder / 'run_result.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('case')
    args = parser.parse_args()
    run(args.case)
