#!/bin/bash
set -euo pipefail

cd /home/user

bash scripts/reproduce.sh
python validate.py --compare
python validate.py --post-reproducer

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh

python - <<'PY'
import json
from pathlib import Path

train_path = Path("scoring/scores_train.json")
test_path = Path("scoring/scores_test.json")
train = json.loads(train_path.read_text())
test = json.loads(test_path.read_text())

for path, obj in ((train_path, train), (test_path, test)):
    for exp_name, exp in obj["experiments"].items():
        for method, metrics in exp["results"].items():
            null_metrics = [name for name, value in metrics.items() if value is None]
            if null_metrics:
                raise SystemExit(f"{path}: {exp_name}/{method} has null metrics: {null_metrics}")

for exp_name, train_exp in train["experiments"].items():
    test_exp = test["experiments"].get(exp_name)
    if test_exp is None:
        raise SystemExit(f"missing test experiment {exp_name}")
    train_methods = set(train_exp["results"])
    test_methods = set(test_exp["results"])
    if train_methods != test_methods:
        raise SystemExit(
            f"{exp_name}: method mismatch train={sorted(train_methods)} test={sorted(test_methods)}"
        )

print(f"wrote {train_path} and {test_path}")
PY
