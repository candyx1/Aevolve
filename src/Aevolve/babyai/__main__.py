"""Generate, teach and evaluate native BabyAI policies."""

import argparse
import json
from dataclasses import asdict
from hashlib import file_digest
from pathlib import Path

from . import (
    SWAP_TASKS,
    TASKS,
    UniformPolicy,
    build_panel,
    build_pool,
    evaluate,
    evaluate_pairs,
    load_panel,
    parent_wins,
    qwen_policy,
    replay,
    save_panel,
    select_course,
    tiny_policy,
    train_course,
)


def _sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _emit(data, path=None):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if path is not None:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    else:
        print(payload, end="")


def _policy(args):
    if args.backend == "uniform":
        if args.weights or args.model:
            raise ValueError("The uniform baseline takes no parameters")
        return UniformPolicy()
    if args.backend == "qwen":
        if not args.model:
            raise ValueError("Supply a local Qwen2.5-VL model directory with --model")
        actor = qwen_policy(args.model, seed=args.seed, device=args.device)
    else:
        if args.model:
            raise ValueError("Use --backend qwen to supply a pretrained model directory")
        actor = tiny_policy(seed=args.seed, device=args.device)
    return actor.restore(args.weights) if args.weights else actor


def _identity(args, actor):
    """Bind curriculum feedback to the exact initialized backend or restored weights."""
    return dict(
        backend=args.backend,
        config=getattr(actor, "config", {}),
        weights_sha256=_sha(args.weights) if args.weights else None,
        initialization_seed=None if args.weights or args.backend == "uniform" else args.seed,
    )


def smoke(fit: bool = False):
    """Construct an explicit synthetic parent-failure fixture, then run both native sides."""
    training = build_panel(4, split="train", base_seed=300, tasks=TASKS)
    pool = build_pool(training)
    fixture = dict.fromkeys(pool, 0)
    courses = {
        arm: select_course(pool, fixture, arm, seed=2, pairs_per_step=4)
        for arm in ("hard", "structure", "finish")
    }
    test = build_panel(1, split="test", base_seed=5000, exclude=training)
    actor = tiny_policy() if fit else UniformPolicy()
    updates = train_course(actor, courses["finish"]) if fit else []
    report, episodes = evaluate_pairs(actor, test, namespace="smoke")
    for records in episodes.values():
        for layout, record in zip(test, records, strict=True):
            replay(layout, record)
    return dict(
        synthetic_all_failed=True,
        arms={k: c.counts() for k, c in courses.items()},
        training_updates=len(updates),
        paired_cpu_replays=2 * report["paired_draws"],
    )


def _actor_options(parser, training=False):
    parser.add_argument(
        "--backend",
        choices=["tiny", "qwen"] if training else ["tiny", "qwen", "uniform"],
        default="tiny" if training else "uniform",
    )
    parser.add_argument("--model", type=Path, help="Local Qwen2.5-VL model directory")
    parser.add_argument("--weights", type=Path, help="Trainable parameters produced by this CLI")
    parser.add_argument("--device", default="cpu")


def _arguments():
    parser = argparse.ArgumentParser(prog="python -m Aevolve.babyai", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("smoke", help="Run a small, model-free CPU contract check")
    check.add_argument("--fit", action="store_true", help="Also fit a tiny RGB + mission policy on CPU")
    panel = commands.add_parser("panel", help="Generate native layouts and certify full success routes")
    panel.add_argument("--tasks", nargs="+", choices=TASKS, default=SWAP_TASKS)
    panel.add_argument("--per-task", type=int, required=True)
    panel.add_argument("--split", choices=("train", "dev", "test"), required=True)
    panel.add_argument("--base-seed", type=int, required=True)
    panel.add_argument("--exclude", type=Path, action="append", default=[])
    panel.add_argument("--output", type=Path, required=True)
    commands_help = {
        "diagnose": "Collect original-condition training wins from a frozen parent",
        "course": "Export the matched decision schedule and its supervision counts",
        "train": "Update a local agent according to one matched course",
        "evaluate": "Run whole native episodes and audit full action traces",
    }
    for name, description in commands_help.items():
        sub = commands.add_parser(name, help=description)
        sub.add_argument("--panel", type=Path, required=True)
        sub.add_argument("--seed", type=int, default=0)
        if name != "course":
            _actor_options(sub, name == "train")
        if name in ("course", "train"):
            sub.add_argument("--arm", choices=("hard", "structure", "finish"), required=True)
            sub.add_argument("--wins", type=Path, required=True)
            sub.add_argument("--heldout", type=Path, action="append", default=[])
            sub.add_argument("--pairs-per-step", type=int, default=8)
        if name == "train":
            sub.add_argument("--microbatch", type=int, default=8)
            sub.add_argument("--lr", type=float, default=5e-5)
        if name == "evaluate":
            sub.add_argument("--draws", type=int, default=1)
            sub.add_argument("--block", type=int, default=64)
            sub.add_argument("--condition", choices=["pair", "clean", "original", "swapped"], default="pair")
        sub.add_argument("--output", type=Path, required=name in ("diagnose", "train"))
    return parser.parse_args()


def main():
    args = _arguments()
    if args.command == "smoke":
        _emit(smoke(args.fit))
        return
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    if args.command == "panel":
        blocked = [row for path in args.exclude for row in load_panel(path)]
        selected = build_panel(
            args.per_task, split=args.split, base_seed=args.base_seed, tasks=args.tasks, exclude=blocked
        )
        save_panel(args.output, selected)
        _emit(dict(layouts=len(selected), sha256=_sha(args.output)))
        return

    rows = load_panel(args.panel)
    h = _sha(args.panel)
    scope = f"babyai/{args.command}/{args.seed}"
    if args.command == "diagnose":
        actor = _policy(args)
        wins = parent_wins(actor, rows, namespace=scope)
        _emit(dict(panel_sha256=h, seed=args.seed, parent=_identity(args, actor), wins=wins), args.output)
    elif args.command in ("course", "train"):
        parent = json.loads(args.wins.read_bytes())
        if parent["panel_sha256"] != h:
            raise ValueError("The parent feedback is for a different panel")
        forbidden = [row for path in args.heldout for row in load_panel(path)]
        pool = build_pool(rows, heldout=forbidden)
        plan = select_course(
            pool, parent["wins"], args.arm, seed=args.seed, pairs_per_step=args.pairs_per_step
        )
        inputs = dict(
            panel_sha256=h,
            feedback_sha256=_sha(args.wins),
            heldout_sha256=[_sha(p) for p in args.heldout],
            parent=parent["parent"],
            counts=plan.counts(),
        )
        if args.command == "course":
            _emit(dict(**inputs, schedule=asdict(plan)), args.output)
        else:
            actor = _policy(args)
            if _identity(args, actor) != parent["parent"]:
                raise ValueError("Training must start from the parent that supplied the diagnostic wins")
            trace = train_course(actor, plan, lr=args.lr, microbatch=args.microbatch)
            actor.save(args.output)
            _emit(dict(arm=args.arm, **inputs, trace=trace, weights_sha256=_sha(args.output)))
    else:
        if any(r.split == "train" for r in rows):
            raise ValueError("Use a dev or test panel for evaluation")
        actor = _policy(args)
        if args.condition == "pair":
            stats, results = evaluate_pairs(actor, rows, namespace=scope, draws=args.draws, block=args.block)
        else:
            records = evaluate(
                actor,
                rows,
                args.condition,
                namespace=f"{scope}/{args.condition}",
                draws=args.draws,
                block=args.block,
            )
            results = {args.condition: records}
            stats = dict(wins=sum(row.win for row in records), episodes=len(records))
        for batch in results.values():
            for index, record in enumerate(batch):
                replay(rows[index // args.draws], record)
        _emit(
            dict(
                panel_sha256=h,
                seed=args.seed,
                policy=_identity(args, actor),
                statistics=stats,
                episodes={c: [asdict(r) for r in z] for c, z in results.items()},
            ),
            args.output,
        )


if __name__ == "__main__":
    main()
