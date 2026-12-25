"""Complete-loop CLI. init/status/submit are CPU-only.

run uses explicit deployment AVAILABLE_GPUS and role subsets through the shared
allocator. Codex transport is CPU-only; managed phases never borrow unlisted
cards or stop unrelated processes.
"""

import argparse
import json
import sys
from pathlib import Path

from Aevolve.core.io import read


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "run"):
        item = sub.add_parser(name)
        item.add_argument("--config", required=True)
        item.add_argument("--deployment", required=True)
        item.add_argument("--workspace", default=".")
    item = sub.add_parser("status")
    item.add_argument("--run-root", required=True)
    item = sub.add_parser("submit")
    item.add_argument("--request", required=True)
    item.add_argument("--response", required=True)
    item = sub.add_parser("template")
    item.add_argument("--model", required=True)
    item.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "status":
            root = Path(args.run_root)
            result = (
                read(root / "status.json")
                if (root / "status.json").exists()
                else dict(stage="INITIALIZED" if (root / "experiment.json").exists() else "NOT_INITIALIZED")
            )
        elif args.command == "template":
            from Aevolve.training.template import create_template

            result = create_template(args.model, args.output)
        elif args.command == "submit":
            from Aevolve.authoring.transport import submit

            request = Path(args.request).resolve()
            req = read(request)
            submit(request.parent.parent, req["key"], read(args.response))
            result = dict(stage="AUTHOR_REPLY_COMMITTED", request=str(request))
        else:
            from Aevolve.orchestration.deployment import load_deployment

            from .loop import Experiment, load_config

            experiment = Experiment(
                load_config(args.config, args.workspace), load_deployment(args.deployment)
            )
            if args.command == "init":
                experiment.initialize()
                result = experiment.state("INITIALIZED", gpu_actions=0)
            else:
                result = experiment.run()
    except (ValueError, KeyError, OSError, RuntimeError, ImportError) as error:
        print(json.dumps(dict(error=str(error)), ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
