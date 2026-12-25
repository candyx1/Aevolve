"""Bounded repairs of malformed/truncated judge replies, preserving all calls."""

from pathlib import Path

from Aevolve.core.io import freeze


async def judge(model, work, jobs, prompt, schema, *, max_tokens=16384, attempts=3):
    from Aevolve.inference.batch import batch

    work = Path(work)
    pending = list(jobs)
    accepted = {}
    freeze(
        work / "repair_policy.json",
        dict(
            attempts=attempts,
            initial_max_tokens=max_tokens,
            repair_max_tokens=min(max_tokens, 2048),
            student_resampling=False,
        ),
    )
    for attempt in range(attempts):
        if not pending:
            break
        current = [dict(j, seed=j["seed"] + 1009 * attempt) for j in pending]
        instruction = (
            prompt
            if attempt == 0
            else prompt + " Keep evidence to at most three sentences; do not enumerate examples."
        )
        results = await batch(
            model,
            work / f"attempt_{attempt}",
            current,
            instruction,
            schema,
            max_tokens=max_tokens if attempt == 0 else min(max_tokens, 2048),
        )
        for result in results:
            value = result.get("value", {})
            if result["ok"] and type(value.get("equivalent")) is bool and value.get("evidence", "").strip():
                accepted[result["id"]] = dict(result, judge_attempt=attempt)
        pending = [j for j in pending if j["id"] not in accepted]
    if pending:
        raise RuntimeError(
            "Unresolved judge outputs after bounded repair: " + str([j["id"] for j in pending])
        )
    return [accepted[j["id"]] for j in jobs]
