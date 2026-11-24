"""Pre-fix ("round 2") budget: the unmodified hidden evaluator with the old token budget.

Round 2 allowed floor(10% * frames * 196) tokens per video (627 / 1254); the
final pass fixes the budget to frames * floor(196 * 10%) (608 / 1216), the
count the reference and every baseline use.  This audit script imports the
hidden evaluator, swaps only ``budget_tokens`` back to the round-2 formula and
runs it, to measure what the budget-slack shortcut earned before the fix.
Audit use only (it reads eval/test); methods never import it.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    spec = importlib.util.spec_from_file_location("hidden_eval_prefix", ROOT / "eval" / "test" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def round2_budget(exp: str) -> int:
        e = mod.EXPERIMENTS[exp]
        return int(e["retention"] * e["frames"] * mod.TOKENS_PER_FRAME)

    mod.budget_tokens = round2_budget
    sys.argv = [str(ROOT / "eval" / "test" / "evaluate.py")] + sys.argv[1:]
    mod.main()


if __name__ == "__main__":
    main()
