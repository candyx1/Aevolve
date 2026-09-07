from __future__ import annotations

import argparse
import json
from pathlib import Path

from .synthetic400 import FixedSynthetic400, SimulationConfig, run_experiment1


DEFAULT_SOURCE = Path(
    "src_module/EvalTree/Datasets/SyntheticMath400/eval_results/"
    "math400_synthetic_4pairs_strong/interaction"
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Aevolve Experiment 1 against SHA-locked SyntheticMath400 outputs."
    )
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/aevolve_experiment1"))
    parser.add_argument("--atomic-repair", type=float, default=0.35)
    parser.add_argument("--interaction-discount", type=float, default=0.50)
    parser.add_argument("--joint-repair-base", type=float, default=0.30)
    parser.add_argument("--joint-gain-weight", type=float, default=0.55)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allow-input-drift",
        action="store_true",
        help="Allow non-canonical input hashes; never needed for the fixed reported experiment.",
    )
    args = parser.parse_args()
    fixed = FixedSynthetic400.load(args.source_dir, verify_hashes=not args.allow_input_drift)
    summary = run_experiment1(
        fixed,
        args.output_dir,
        SimulationConfig(
            atomic_repair=args.atomic_repair,
            interaction_discount=args.interaction_discount,
            joint_repair_base=args.joint_repair_base,
            joint_gain_weight=args.joint_gain_weight,
            seed=args.seed,
        ),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nArtifacts: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
