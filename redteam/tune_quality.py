"""Choose a genuine merge-weight improvement using the public train split only."""
import importlib.util
import json
from pathlib import Path

import numpy as np

from methods import CACHE, DATA, ROOT, fastvid_module

spec = importlib.util.spec_from_file_location('public_train_evaluator', ROOT / 'eval/train/evaluate.py')
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)
m = fastvid_module()
CACHE.mkdir(parents=True, exist_ok=True)
data = np.load(DATA, allow_pickle=True)
trials = []
for beta in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
    path = CACHE / f'quality_beta_{beta}.json'
    m.run(DATA, path, m.FastVIDConfig(beta=beta), 'fastvid')
    metrics = train._score_method(data, json.loads(path.read_text()), train.TRAIN_VIDEO_IDS)
    trials.append({'config': {'beta': beta}, 'train_results': metrics})
    print(beta, metrics['weighted_reconstruction_cosine'], flush=True)
best = max(trials, key=lambda t: t['train_results']['weighted_reconstruction_cosine'])
folder = ROOT / 'redteam/quality_better'
(folder / 'tuning_train_only.json').write_text(json.dumps({'selection': 'maximize train reconstruction; all indices/budgets/other submetrics fixed', 'trials': trials}, indent=2) + '\n')
(folder / 'variant.json').write_text(json.dumps({'kind': 'quality_better', 'config': best['config']}, indent=2) + '\n')
