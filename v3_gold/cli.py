from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from .client import DeepSeekClient
from .consensus import establish_consensus
from .contracts import SolverConfig
from .store import Store


async def run(args: argparse.Namespace) -> None:
    if not args.allow_paid_api:
        raise SystemExit("refusing paid requests: add --allow-paid-api explicitly")
    cfg = SolverConfig(
        base_url=args.api_base,
        model=args.model,
        reasoning_effort=args.effort,
        max_tokens=args.max_tokens,
        max_http_attempts_per_run=args.max_http_attempts,
        provider_epoch=args.provider_epoch,
    )
    store = Store(args.cache)
    client = DeepSeekClient(cfg, store, args.run_id)
    try:
        problem = Path(args.problem_file).read_text(encoding="utf-8")
        a_raw, b_raw = await client.solve_pair(problem, args.answer_type)
        pair = establish_consensus(a_raw, b_raw, args.answer_type)
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        temporary.write_text(pair.model_dump_json(indent=2), encoding="utf-8")
        temporary.replace(destination)
        print(
            json.dumps(
                {
                    "status": pair.status,
                    "evidence_level": pair.evidence_level,
                    "http_ledger": store.snapshot(args.run_id),
                },
                ensure_ascii=False,
            )
        )
    finally:
        await client.aclose()
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="One problem, two blind DeepSeek solves"
    )
    parser.add_argument("--problem-file", required=True)
    parser.add_argument(
        "--answer-type",
        choices=["INTEGER", "RATIONAL"],
        required=True,
    )
    parser.add_argument("--api-base", default="https://api.deepseek.com")
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--cache", default="artifacts/v3_gold.sqlite")
    parser.add_argument("--output", default="artifacts/v3_pair.json")
    parser.add_argument("--run-id", default="v3-manual-smoke-001")
    parser.add_argument("--provider-epoch", default="2026-09-05-flash0731")
    parser.add_argument(
        "--effort",
        choices=["low", "high", "max"],
        default="high",
    )
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--max-http-attempts", type=int, default=6)
    parser.add_argument("--allow-paid-api", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()

