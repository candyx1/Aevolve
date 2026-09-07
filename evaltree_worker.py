"""EvalTree-environment worker exporting Stage 4.5 results as JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


_PACKAGE_PARENT = Path(__file__).resolve().parent.parent
if str(_PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_PARENT))

from Aevolve.evaltree_bridge import (  # noqa: E402
    EvalTreeBridge,
    synthetic400_artifacts,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export EvalTree crossover cards for Aevolve.")
    parser.add_argument("--evaltree-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recompute-crossover", action="store_true")
    args = parser.parse_args()

    root = args.evaltree_root.expanduser().resolve()
    result = EvalTreeBridge(root).load(
        synthetic400_artifacts(root),
        use_fixed_crossover=not args.recompute_crossover,
        min_support=15,
        accuracy_threshold=0.50,
        min_interaction_gain=0.20,
    )
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
