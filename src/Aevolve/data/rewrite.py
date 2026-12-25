"""COMMON clean-proof reconstruction and separate verifier-guided repair.

Fixed questions/answers and original generation provenance remain unchanged.
Managed teachers use explicit AVAILABLE_GPUS/EDITOR_GPUS via shared batch.
There is no original-proof fallback, minimum-length gate or new problem gate.
"""

from pathlib import Path

from Aevolve.core.io import file_hash, freeze, read, stable_hash
from Aevolve.data.messages import TARGET_MESSAGE_PROTOCOL

FLAGS = (
    "answer_consistent",
    "conditions_preserved",
    "logic_complete",
    "self_consistent",
    "no_unresolved_contradiction",
    "final_supported",
    "valid",
)
REWRITE_SCHEMA = dict(
    type="object",
    properties=dict(
        difficulty=dict(type="string", enum=["EASY", "MEDIUM", "HARD"]),
        clean_solution=dict(type="string", minLength=1),
        final_answer=dict(type="string", minLength=1),
    ),
    required=["difficulty", "clean_solution", "final_answer"],
    additionalProperties=False,
)
VERIFY_SCHEMA = dict(
    type="object",
    properties={**{k: dict(type="boolean") for k in FLAGS}, "critical_error": dict(type=["string", "null"])},
    required=[*FLAGS, "critical_error"],
    additionalProperties=False,
)


def equivalent(answer, expected):
    if str(answer).strip() == str(expected).strip():
        return True
    from Aevolve.evaluation.equivalence import equivalent as check
    from Aevolve.evaluation.scalar import scalar_latex

    return check(scalar_latex(answer), scalar_latex(expected)) is True


async def reconstruct(
    rows, teacher, verifier, work, tokenizer, prompts, *, max_attempts=5, seed=20261020, drop_failed=False
):
    from Aevolve.inference.batch import batch
    from Aevolve.inference.resources import reuse_model_services
    from Aevolve.training.full_sft import encode_sample

    work = Path(work)
    protocol = dict(
        rows_sha256=stable_hash(rows),
        teacher=teacher,
        verifier=verifier,
        prompts=prompts,
        max_attempts=max_attempts,
        seed=seed,
        original_solution_fallback=False,
    )
    if drop_failed:
        protocol["failure_policy"] = "DROP_AFTER_BOUNDED_REPAIR_NO_ORIGINAL_FALLBACK"
    freeze(work / "protocol.json", protocol)
    if (work / "complete.json").exists():
        if file_hash(work / "verified.json") != read(work / "complete.json")["verified_sha256"]:
            raise ValueError("Rewritten export changed")
        return read(work / "verified.json")
    if not rows or len({r["problem_id"] for r in rows}) != len(rows):
        raise ValueError("Empty or duplicate rewrite inputs")
    pending = {row["problem_id"]: row for row in rows}
    accepted = {}
    feedback = {}
    async with reuse_model_services():
        for attempt in range(max_attempts):
            jobs = [
                dict(
                    id=pid,
                    seed=seed + 1009 * attempt,
                    payload=dict(
                        problem=row["problem"],
                        long_exploratory_reasoning="NOT_SUPPLIED_COMMON_ANSWER_CONDITIONED_RECONSTRUCTION",
                        teacher_final_solution_evidence=row["teacher_solution"],
                        frozen_reference_answer=row["expected_answer"],
                        prior_feedback=feedback.get(pid, "NONE; first clean reconstruction"),
                    ),
                )
                for pid, row in pending.items()
            ]
            if not jobs:
                break
            rewritten = await batch(
                teacher,
                work / f"attempt_{attempt}/rewrite",
                jobs,
                prompts["rewrite"],
                REWRITE_SCHEMA,
                temperature=0 if attempt == 0 else 0.2,
                max_tokens=16384,
            )
            candidates = {}
            checks = []
            for result in rewritten:
                pid = result["id"]
                row = pending[pid]
                if not result["ok"]:
                    feedback[pid] = "REWRITE_CALL: " + result.get("error", "unknown")
                    continue
                value = result["value"]
                if not equivalent(value["final_answer"], row["expected_answer"]):
                    feedback[pid] = "Answer disagrees with frozen reference"
                    continue
                if any(ord(c) < 32 and c not in "\n\t\r" for c in value["clean_solution"]):
                    feedback[pid] = "Escape LaTeX backslashes in valid JSON"
                    continue
                proof = value["clean_solution"].strip() + "\n\n\\boxed{" + str(row["expected_answer"]) + "}"
                proposed = dict(row, teacher_solution=proof, difficulty=value["difficulty"])
                try:
                    encoded = encode_sample(tokenizer, proposed, 8192, TARGET_MESSAGE_PROTOCOL)
                    if encoded["truncated"] or len(encoded["input_ids"]) > 8128:
                        raise ValueError("Complete supervision exceeds token budget")
                except ValueError as error:
                    feedback[pid] = str(error)
                    continue
                candidates[pid] = proposed
                checks.append(
                    dict(
                        id=pid,
                        seed=seed + 1009 * attempt,
                        payload=dict(
                            problem=row["problem"],
                            clean_solution=value["clean_solution"],
                            proposed_final_answer=value["final_answer"],
                            frozen_reference_answer=row["expected_answer"],
                        ),
                    )
                )
            verdicts = (
                await batch(
                    verifier,
                    work / f"attempt_{attempt}/verify",
                    checks,
                    prompts["verify"],
                    VERIFY_SCHEMA,
                    temperature=0,
                    max_tokens=16384,
                )
                if checks
                else []
            )
            for result in verdicts:
                pid = result["id"]
                verdict = result.get("value", {})
                if result["ok"] and all(verdict.get(k) is True for k in FLAGS):
                    accepted[pid] = dict(
                        candidates[pid],
                        clean_attempt=attempt,
                        clean_verifier=verdict,
                        rewrite_evidence=dict(
                            attempt=attempt,
                            teacher=teacher["identity"],
                            verifier=verifier["identity"],
                            request_response_cache=str(work / f"attempt_{attempt}"),
                            same_model_verifier=teacher["identity"] == verifier["identity"],
                        ),
                    )
                else:
                    feedback[pid] = "VERIFIER: " + str(
                        verdict.get("critical_error") or result.get("error", "Rejected proof")
                    )
            pending = {pid: row for pid, row in pending.items() if pid not in accepted}
    freeze(work / "rejected.json", [dict(problem_id=pid, feedback=feedback.get(pid)) for pid in pending])
    if pending and not drop_failed:
        raise RuntimeError("COMMON proof repair required; inspect " + str(work / "rejected.json"))
    result = [accepted[row["problem_id"]] for row in rows if row["problem_id"] in accepted]
    freeze(work / "verified.json", result)
    freeze(
        work / "complete.json",
        dict(
            verified_sha256=file_hash(work / "verified.json"),
            count=len(result),
            **(
                dict(rejected=len(pending), rejected_sha256=file_hash(work / "rejected.json"))
                if drop_failed
                else {}
            ),
        ),
    )
    return result
