"""Shared study CLI. GPU execution requires explicit deployment allocation.

AVAILABLE_GPUS is required for train/run/evaluate; TARGET_GPUS, EDITOR_GPUS,
TRAIN_GPUS are subsets. TRAIN_GPU defaults to the first allowed GPU. Managed
services use shared r6_services.configure_resources. CPU commands allocate none.
"""

import argparse
import json
import sys
from pathlib import Path

from .evaluation.summary import summary
from .orchestration.inspection import plan, status, validate_study
from .protocols.common.spec import load_spec


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in (
        "validate",
        "plan",
        "status",
        "summary",
        "audit",
        "prepare",
        "select",
        "train",
        "run",
        "report",
    ):
        item = commands.add_parser(name)
        item.add_argument("--config", required=True)
        item.add_argument("--workspace")
        if name == "summary":
            item.add_argument("--label", action="append")
        if name in ("prepare", "train", "run"):
            item.add_argument("--deployment", required=True)
        if name in ("prepare", "select"):
            item.add_argument("--checkpoint-root", required=True)
        if name == "prepare":
            item.add_argument("--source-config", required=True)
            item.add_argument("--source-workspace")
        if name == "report":
            item.add_argument("--families", required=True)
            item.add_argument("--output", required=True)
            item.add_argument("--draws", type=int, default=20000)
            item.add_argument("--plots", action="store_true")
    item = commands.add_parser("evaluate")
    item.add_argument("--payload", required=True)
    item.add_argument("--phase", choices=["raw", "grade"], required=True)
    item.add_argument("--deployment", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "evaluate":
            from .core.io import read
            from .evaluation.runner import run_phase
            from .orchestration.deployment import load_deployment

            run_phase(read(args.payload), args.phase, load_deployment(args.deployment))
            result = dict(status="PHASE_COMPLETE", phase=args.phase)
        else:
            spec = load_spec(args.config, repository=args.workspace)
            if args.command == "summary":
                result = summary(spec, args.label)
            elif args.command in ("validate", "plan", "status"):
                result = {"validate": validate_study, "plan": plan, "status": status}[args.command](spec)
            elif args.command == "audit":
                from .protocols.common.audit import audit_inputs

                result = audit_inputs(spec)
            elif args.command == "prepare":
                from .orchestration.deployment import load_deployment
                from .protocols.common.prepare import prepare

                source = load_spec(args.source_config, repository=args.source_workspace)
                result = prepare(spec, source, load_deployment(args.deployment), args.checkpoint_root)
            elif args.command == "select":
                from .core.io import locked, read
                from .protocols.common.selection import select

                with locked(spec.run_root, "selection.lock"):
                    select(spec, Path(args.checkpoint_root))
                result = read(spec.run_root / "selection_receipt.json")
            elif args.command == "report":
                from .evaluation.report import report

                result = report(spec, args.families, args.output, draws=args.draws, plots=args.plots)
            else:
                from .orchestration.deployment import load_deployment
                from .protocols.common.pipeline import run, train

                deployment = load_deployment(args.deployment)
                if args.command == "run":
                    result = run(spec, deployment)
                else:
                    from .core.io import locked

                    validate_study(spec)
                    with locked(spec.run_root, "pipeline.lock"):
                        train(spec, deployment)
                    result = dict(status="TRAINING_QUEUE_COMPLETE", study=spec.name)
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        print(json.dumps(dict(error=str(error)), ensure_ascii=False), file=sys.stderr)
        return 2
    except ImportError as error:
        print(
            json.dumps(dict(error=str(error), install='pip install -e ".[execution]"'), ensure_ascii=False),
            file=sys.stderr,
        )
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
