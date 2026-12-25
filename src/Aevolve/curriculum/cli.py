"""Command line for paired MATH and Coding curricula."""

import argparse
import json
from pathlib import Path

from ..core.io import freeze, jsonl, read, stable_hash, write_jsonl
from . import text
from .generators import generate
from .pool import build_courses, index_questions, pairs
from .scoring import compare_scores, render, replay_feedback, score


def _write(path, data):
    """Keep an existing run immutable, including its plan and randomization."""
    freeze(path, data)
    print(path)


def _generate(args):
    rows = list(generate(args.domain, compact=not args.original_only))
    for split in ("train", "heldout"):
        bank = [q for q in rows if q["split"] == split]
        count = sum(1 for _ in pairs(bank))
        print(f"{split}: {count} pairs, {len(bank)} questions")
        _write(args.out / f"{split}.json", bank)


def _prompts(args):
    bank = index_questions(read(args.bank))
    write_jsonl(args.out, (dict(question_id=k, prompt=render(row)) for k, row in bank.items()))


def _sample(args):
    bank = read(args.bank)
    index_questions(bank)
    model, tokenizer = text.load(args.model, args.device)
    write_jsonl(
        args.out,
        text.sample(
            bank,
            model,
            tokenizer,
            k=args.k,
            seed=args.seed,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
        ),
    )


def _score(args):
    _write(
        args.out,
        score(
            read(args.bank),
            jsonl(args.answers),
            purpose=args.purpose,
            k=args.k,
            arm=args.arm,
            seed=args.seed,
            panel=args.panel,
        ),
    )


def _select(args):
    bank, scores = read(args.bank), read(args.scores)
    quotas = None
    if args.quotas:
        entries = read(args.quotas)
        quotas = {(entry["origin"], entry["version"]): entry["count"] for entry in entries}
        if len(quotas) != len(entries):
            raise ValueError("Duplicate quota")
    courses = build_courses(
        bank, scores, mode=args.mode, seed=args.seed, quotas=quotas, per_stratum=args.per_stratum
    )
    assignments = {arm: [q["pair_id"] for q in course[::2]] for arm, course in courses.items()}
    _write(
        args.out / "plan.json",
        dict(mode=args.mode, seed=args.seed, scores_hash=stable_hash(scores), pairs=assignments),
    )
    for arm, course in courses.items():
        _write(args.out / f"{arm}.json", course)


def _train(args):
    result = text.train(read(args.course), args.model, args.out, read(args.config), args.resume)
    print(json.dumps(result, indent=2))


def _feedback(args):
    _write(args.out, replay_feedback(read(args.course), jsonl(args.trajectories)))


def _compare(args):
    results = compare_scores(
        (read(p) for p in args.scores),
        treatment=args.treatment,
        baseline=args.baseline,
        draws=args.draws,
        seed=args.seed,
    )
    _write(args.out, results)
    print(json.dumps(results["overall"]["pooled"], indent=2))


def _demo(args):
    """Exercise the real scoring and assignment path using labelled CPU fixtures."""
    from .generators import math_internal

    bank = []
    for row in math_internal.build()[:16]:
        qid = row.pop("id")
        bank.append(
            dict(
                row,
                question_id=qid,
                source="internal",
                domain="math",
                version="original",
                split="train",
                pair_id=f"{row['block']}/{row['level']}",
            )
        )
    answers = (
        dict(
            question_id=q["question_id"],
            sample_index=i,
            prompt_tokens=len(render(q).split()),
            response=r"\boxed{" + q["answer"] + "}" if i == 0 else "",
        )
        for q in bank
        for i in range(2)
    )
    scores = score(bank, answers, purpose="calibration", k=2)
    courses = build_courses(bank, scores, mode="matched", seed=0, per_stratum=4)
    result = {arm: [r["pair_id"] for r in rows[::2]] for arm, rows in courses.items()}
    print("CPU fixture using known answers and whitespace lengths. No model scores.")
    print(json.dumps(result, indent=2))


def parser():
    root = argparse.ArgumentParser(prog="aevolve", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)

    def command(name, handler, description, *inputs, output=True, seed=False, k=False):
        cmd = commands.add_parser(name, help=description, description=description)
        cmd.set_defaults(handler=handler)
        for key in inputs:
            cmd.add_argument("--" + key, type=Path, required=True)
        if output:
            cmd.add_argument("--out", type=Path, required=True)
        if seed:
            cmd.add_argument("--seed", type=int, default=0)
        if k:
            cmd.add_argument("--k", type=int, default=8, help="samples per question")
        return cmd

    command("demo", _demo, "Try grading and selection without a model", output=False)
    cmd = command("generate", _generate, "Build disjoint training and holdout banks")
    cmd.add_argument("--domain", required=True, choices=("math", "coding"))
    cmd.add_argument("--original-only", action="store_true", help="omit expanded Coding variants")
    command("prompts", _prompts, "Export only question IDs and model-visible prompts", "bank")
    cmd = command(
        "sample", _sample, "Sample from a local causal LM into JSONL", "bank", "model", seed=True, k=True
    )
    cmd.add_argument("--device", default="cpu")
    cmd.add_argument("--max-new-tokens", type=int, default=512)
    cmd = command("score", _score, "Grade a complete JSONL grid", "bank", "answers", k=True)
    cmd.add_argument("--purpose", choices=("calibration", "evaluation"), required=True)
    cmd.add_argument("--arm", default="")
    cmd.add_argument("--panel", default="")
    cmd.add_argument("--seed", type=int, default=0, help="training seed, shared across arms")
    cmd = command("select", _select, "Build aligned course files", "bank", "scores", seed=True)
    cmd.add_argument("--mode", choices=("matched", "overlap", "learnable"), required=True)
    group = cmd.add_mutually_exclusive_group()
    group.add_argument("--per-stratum", type=int, default=1)
    group.add_argument("--quotas", type=Path, help="JSON array of origin, version, count records")
    cmd = command("train", _train, "Run online GRPO using a local model", "course", "model", "config")
    cmd.add_argument("--resume", type=Path, help="trusted checkpoint from this run")
    command("feedback", _feedback, "Replay complete Coding training epochs", "course", "trajectories")
    cmd = command("compare", _compare, "Compare two arms over paired evaluation grids", seed=True)
    cmd.add_argument("--scores", type=Path, nargs="+", required=True)
    cmd.add_argument("--draws", type=int, default=5000)
    cmd.add_argument("--treatment", default="structure")
    cmd.add_argument("--baseline", default="difficulty")
    return root


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.command in {"sample", "prompts"} and args.out.exists():
            raise FileExistsError(f"Output already exists: {args.out}")
        args.handler(args)
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
