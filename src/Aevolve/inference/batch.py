"""Resumable structured model stages; GPU ownership comes from measured_phase.

AVAILABLE_GPUS is the physical allowlist; EDITOR_GPUS/EDITOR_TP select inference
subsets. External roles use environment credentials and zero local GPU usage.
"""

import json
import os
import uuid
from itertools import zip_longest
from pathlib import Path

import jsonschema

from Aevolve.core.io import atomic_json, freeze, read, stable_hash

from .client import (
    Client,
    ReplicaDispatcher,
    gather_requests,
    instruction_user_text,
    structured,
)
from .recovery import recover_local_pending
from .timing import measured_phase


def validate_contract(value, schema):
    jsonschema.Draft202012Validator(schema).validate(value)
    return value


def prepare(spec, work, jobs, prompt, schema, *, temperature=0, max_tokens=None, thinking=False):
    work = Path(work)
    if spec.get("managed"):
        if not spec.get("checkpoint_path"):
            raise ValueError("Managed inference requires a local checkpoint")
    else:
        required = ("model", "identity", "api_bases", "api_key_env")
        if any(not spec.get(key) for key in required):
            raise ValueError("External inference requires model, identity, api_bases and api_key_env")
        if spec.get("checkpoint_path"):
            raise ValueError("External inference must not claim a local checkpoint")
        if not os.environ.get(spec["api_key_env"]):
            raise ValueError("Missing external API credential environment variable: " + spec["api_key_env"])
    freeze(
        work / "protocol.json",
        dict(
            spec=spec,
            jobs=jobs,
            prompt=prompt,
            schema=schema,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking=thinking,
        ),
    )
    items = {j["id"]: work / "items" / (stable_hash(j["id"]) + ".json") for j in jobs}
    if len(items) != len(jobs):
        raise ValueError("Duplicate job IDs")
    pending = [j for j in jobs if not items[j["id"]].exists()]
    if pending:
        calls = work / "calls"
        if spec.get("managed"):
            recover_local_pending(calls)
        else:
            # A cancelled external request may already have consumed paid tokens.
            # Only responses which the provider explicitly rejected are safe to
            # retry.  STARTED requests remain visible and block automatic replay.
            ambiguous = []
            for path in calls.glob("*.pending.json"):
                record = read(path)
                if record.get("state") == "HTTP_REJECTED":
                    path.rename(path.with_suffix(".rejected-" + uuid.uuid4().hex + ".json"))
                else:
                    ambiguous.append(path)
            if ambiguous:
                raise RuntimeError(
                    f"{len(ambiguous)} unresolved external API requests in {calls}; "
                    "inspect them before any paid retry"
                )
    return dict(
        work=work,
        jobs=jobs,
        items=items,
        pending=pending,
        prompt=prompt,
        schema=schema,
        spec=spec,
        temperature=temperature,
        max_tokens=max_tokens,
        thinking=thinking,
        completed=len(jobs) - len(pending),
    )


async def execute_job(group, client, job):
    result = dict(id=job["id"], ok=False)
    schema = group["schema"]
    instruction = (
        group["prompt"] + "\nReturn only the final JSON object matching this schema: " + json.dumps(schema)
    )
    try:
        user_text = instruction_user_text(group["spec"], instruction, job["payload"])
        response_format = (
            {"type": "json_object"}
            if group["spec"].get("json_schema_supported") is False
            else {"type": "json_schema", "json_schema": dict(name="output", strict=True, schema=schema)}
        )
        response = await client.chat(
            instruction,
            user_text,
            seed=job["seed"],
            temperature=group["temperature"],
            max_tokens=group["max_tokens"],
            response_format=None if group["thinking"] else response_format,
        )
        result["response"] = response
        if response["finish_reason"] != "stop":
            raise ValueError("Unfinished model output: " + str(response["finish_reason"]))
        result["value"] = validate_contract(structured(response["text"], strict=True), schema)
        result["ok"] = True
    except (ValueError, KeyError, TypeError, jsonschema.ValidationError) as exc:
        result["error"] = str(exc)
    atomic_json(group["items"][job["id"]], result)
    group["completed"] += 1
    if group["completed"] % 25 == 0 or group["completed"] == len(group["jobs"]):
        print(group["work"].name, group["completed"], "/", len(group["jobs"]), flush=True)


def results(group):
    return [read(group["items"][j["id"]]) for j in group["jobs"]]


async def batch(spec, work, jobs, prompt, schema, *, temperature=0, max_tokens=None, thinking=False):
    group = prepare(
        spec, work, jobs, prompt, schema, temperature=temperature, max_tokens=max_tokens, thinking=thinking
    )
    if group["pending"]:
        async with measured_phase(spec, work) as effective:
            client = Client(effective, group["work"] / "calls")
            await gather_requests(*(execute_job(group, client, j) for j in group["pending"]))
    return results(group)


async def batch_groups(spec, work, groups):
    """Independent schemas/caches, interleaved requests, one deployment and capacity budget."""
    prepared = {name: prepare(spec, Path(work) / name, **group) for name, group in groups.items()}
    pending = [g for g in prepared.values() if g["pending"]]
    if pending:
        async with measured_phase(spec, Path(work) / "dispatch") as effective:
            dispatcher = ReplicaDispatcher(effective["api_bases"], effective.get("concurrency", 8))
            clients = [Client(effective, g["work"] / "calls", dispatcher=dispatcher) for g in pending]
            tasks = []
            for row in zip_longest(*(g["pending"] for g in pending)):
                tasks.extend(
                    execute_job(g, client, job)
                    for g, client, job in zip(pending, clients, row)
                    if job is not None
                )
            await gather_requests(*tasks)
    return {name: results(group) for name, group in prepared.items()}
