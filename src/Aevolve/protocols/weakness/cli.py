"""Weakness study CLI; audit/report are CPU-only.

GPU execution requires deployment AVAILABLE_GPUS, explicit TRAIN_GPUS and
TARGET_GPUS/EDITOR_GPUS subsets. TRAIN_GPU defaults to the first allowed card.
Managed phases delegate allocation to inference.r6_services.configure_resources.
"""

import argparse
import json
import sys
from pathlib import Path

from .spec import SAFE_NAME, load_spec


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "prepare", "run", "report"):
        item = commands.add_parser(name)
        item.add_argument("--config", required=True)
        item.add_argument("--workspace", default=".")
        if name in ("prepare", "run"):
            item.add_argument("--deployment", required=True)
        if name == "prepare":
            item.add_argument("--template", required=True)
        if name == "report":
            item.add_argument("--reference", action="append", required=True, metavar="NAME=DIRECTORY")
            item.add_argument("--output", required=True)
            item.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args(argv)
    try:
        spec = load_spec(args.config, workspace=args.workspace)
        from .pipeline import audit_inputs, prepare, report, run

        if args.command == "audit":
            result = audit_inputs(spec)
        elif args.command in ("prepare", "run"):
            from Aevolve.orchestration.deployment import load_deployment

            deployment = load_deployment(args.deployment)
            result = (
                prepare(spec, deployment, args.template)
                if args.command == "prepare"
                else run(spec, deployment)
            )
        else:
            references = {}
            for entry in args.reference:
                name, separator, directory = entry.partition("=")
                if not separator or not SAFE_NAME.fullmatch(name) or not directory or name in references:
                    raise ValueError("Use distinct safe NAME=DIRECTORY references")
                references[name] = Path(directory)
            report(spec, references, output=args.output, draws=args.draws)
            result = dict(
                status="READ_ONLY_REPORT_COMPLETE", output=str(args.output), independently_new_observations=0
            )
    except (ValueError, KeyError, OSError, RuntimeError, ImportError) as error:
        print(json.dumps(dict(error=str(error)), ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
