"""Shared COMMON raw/grade execution for E1/E4 and new frozen-pool studies.

AVAILABLE_GPUS required; TARGET_GPUS/EDITOR_GPUS are allowed subsets. Raw uses
TP1 and 64 requests per replica; grading uses TP2 via shared configure_resources.
TRAIN_GPU defaults to the first allowed GPU. Phases release only owned services.
New output protocol identity prevents reuse of old inference caches by accident.
"""

import asyncio
import os
from pathlib import Path

from Aevolve.core.io import file_hash, freeze, locked, read, stable_hash, write_jsonl
from Aevolve.data.messages import TARGET_MESSAGE_PROTOCOL, target_messages
from Aevolve.inference.r6_services import gpu_list

from .payloads import PROTOCOL, verify_payload
from .sampling import measurement_seeds, point_streams, point_tasks

NUMERICAL_ENV = dict(
    VLLM_BATCH_INVARIANT="1",
    VLLM_ATTENTION_BACKEND="FLASH_ATTN",
    CUBLAS_WORKSPACE_CONFIG=":16:8",
    CUBLASLT_WORKSPACE_SIZE="1",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    CUDA_DEVICE_ORDER="PCI_BUS_ID",
)


def model_spec(payload, deployment):
    from Aevolve.inference.resources import resolve_spec

    return resolve_spec(
        dict(
            model="COMMON-stable-" + payload["label"],
            checkpoint_path=payload["model"],
            tokenizer_path=deployment["tokenizer_path"],
            managed=True,
            tp=1,
            concurrency=64,
            vllm_env=deployment.get("vllm_env", "vllm-cu128"),
            hf_overrides={"max_position_embeddings": 32768},
            max_model_len=32768,
            max_tokens=16384,
            utilization=0.90,
            enforce_eager=True,
            timeout=7200,
            max_num_batched_tokens=16384,
            enable_prefix_caching=False,
            enable_chunked_prefill=True,
            http_retries=0,
            numerical_protocol="SM120_FIXED_MATMUL_BATCH_INVARIANT_FLASH_ATTN_EAGER_NO_PREFIX_FA2_MINQ2_V3",
            stable_worker_cls="Aevolve.inference.sm120_worker.StableSM120Worker",
            worker_sha256=file_hash(Path(__file__).parents[1] / "inference/sm120_worker.py"),
            guard_sha256=file_hash(Path(__file__).parents[1] / "inference/stable_guard.py"),
            server_environment=NUMERICAL_ENV,
            stable_adapter_sha256=file_hash(Path(__file__)),
            routing_policy="stable_hash(actual_messages) modulo explicit replica count",
        )
    )


def prepare_phase(payload, folder, rows, spec, tokenizer, *, repeat=False):
    folder = Path(folder)
    allowed = gpu_list(os.environ["AVAILABLE_GPUS"], "AVAILABLE_GPUS")
    chosen = gpu_list(os.environ.get("TARGET_GPUS", os.environ["AVAILABLE_GPUS"]), "TARGET_GPUS")
    if not set(chosen) <= set(allowed):
        raise ValueError("Target GPUs outside allocation")
    editor = gpu_list(os.environ.get("EDITOR_GPUS", os.environ["AVAILABLE_GPUS"]), "EDITOR_GPUS")
    if not set(editor) <= set(allowed):
        raise ValueError("Editor GPUs outside allocation")
    benchmark = payload["kind"] == "benchmark"
    profile = (
        ("K8_REPEAT_LAST" if repeat else "K8_MEASUREMENT_ONLY")
        if benchmark
        else ("stable_repeat" if repeat else "stable_k8_cal8")
    )
    if "seed_indices" in payload:
        profile = "FIXED_GRID_REPEAT_LAST" if repeat else "FIXED_GRID_MEASUREMENT_ONLY"
    task_list = point_tasks(rows, payload, repeat=repeat)
    work = folder / "evaluations/stage" / payload["label"]
    freeze(folder / "inputs/questions.json", rows)
    contract = dict(
        version=PROTOCOL,
        label=payload["label"],
        model=spec,
        mode="student",
        model_arm=payload["arm"],
        epoch=payload["epoch"],
        optimizer_step=payload["step"],
        trials=len(task_list),
        questions_sha256=stable_hash(rows),
        temperature=0.7,
        top_p=0.95,
        max_new_tokens=16384,
        max_model_length=32768,
        seed_formula="20261020+seed_index*1000003",
        sampling_profile=profile,
        total_concurrency=64 * len(chosen),
        allowed_gpus=",".join(map(str, allowed)),
        target_gpus=",".join(map(str, chosen)),
        editor_gpus=",".join(map(str, editor)),
        payload_sha256=stable_hash(payload),
        source_sha256=file_hash(Path(__file__)),
    )
    if "seed_indices" in payload:
        contract["seed_indices"] = measurement_seeds(payload)
    freeze(work / "protocol.json", contract)
    messages = []
    for row in rows:
        prompt = target_messages(row["problem"], TARGET_MESSAGE_PROTOCOL)
        ids = tokenizer.apply_chat_template(
            prompt, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        if (
            not isinstance(ids, list)
            or any(type(value) is not int for value in ids)
            or len(ids) + 16384 + 64 > 32768
        ):
            raise ValueError("Cannot provide full output budget for " + row["question_id"])
        messages.append(
            dict(
                question_id=row["question_id"], messages=prompt, prompt_tokens=len(ids), max_new_tokens=16384
            )
        )
    freeze(folder / "preflight/actual_messages.json", messages)
    return work, task_list


async def infer_phase(payload, folder, rows, spec, tokenizer, *, repeat=False):
    from Aevolve.inference.client import gather_requests
    from Aevolve.inference.recovery import recover_local_pending
    from Aevolve.inference.resources import model_phase
    from Aevolve.inference.stable import PinnedDispatcher, StableClient

    work, task_list = prepare_phase(payload, folder, rows, spec, tokenizer, repeat=repeat)
    if (work / "complete.json").exists():
        marker = read(work / "complete.json")
        if marker["protocol_sha256"] != file_hash(work / "protocol.json"):
            raise ValueError("Cached inference protocol changed")
        return
    expected = {stable_hash({k: v for k, v in task.items() if k != "row"}) + ".json" for task in task_list}
    if {p.name for p in (work / "trials").glob("*.json")} - expected:
        raise ValueError("Unexpected cached trials")
    recover_local_pending(work / "calls")
    async with model_phase(spec, work / "services", target=True) as effective:
        chosen = gpu_list(os.environ.get("TARGET_GPUS", os.environ["AVAILABLE_GPUS"]), "TARGET_GPUS")
        if len(effective["api_bases"]) != len(chosen) or effective["concurrency"] != 64:
            raise ValueError("Allocation, routes and concurrency differ")
        freeze(work / "effective_deployment.json", effective)
        dispatcher = PinnedDispatcher(effective["api_bases"], 64)
        sem = asyncio.Semaphore(128 * len(chosen))

        async def one(task):
            path = work / "trials" / (stable_hash({k: v for k, v in task.items() if k != "row"}) + ".json")
            if path.exists():
                if read(path)["protocol_sha256"] != file_hash(work / "protocol.json"):
                    raise ValueError("Trial belongs to another protocol")
                return
            async with sem:
                prompt = target_messages(task["row"]["problem"], TARGET_MESSAGE_PROTOCOL)
                client = StableClient(dict(effective, top_p=0.95), work / "calls", dispatcher=dispatcher)
                client.tokenizer = tokenizer
                response = await client.chat(
                    prompt[0]["content"],
                    prompt[1]["content"],
                    seed=20261020 + task["seed_index"] * 1000003,
                    temperature=0.7,
                    max_tokens=16384,
                )
                freeze(
                    path,
                    dict(
                        question_id=task["question_id"],
                        stream=task["stream"],
                        seed_index=task["seed_index"],
                        seed=20261020 + task["seed_index"] * 1000003,
                        label=payload["label"],
                        model_identity=payload["model_identity"],
                        response=response,
                        protocol_sha256=file_hash(work / "protocol.json"),
                    ),
                )

        await gather_requests(*(one(task) for task in task_list))
    if {p.name for p in (work / "trials").glob("*.json")} != expected:
        raise ValueError("Inference did not produce exact trial set")
    freeze(
        work / "complete.json", dict(trials=len(task_list), protocol_sha256=file_hash(work / "protocol.json"))
    )


async def raw(payload, output, deployment):
    from transformers import AutoTokenizer

    rows = verify_payload(payload)
    os.environ.update(NUMERICAL_ENV)
    spec = model_spec(payload, deployment)
    tokenizer = AutoTokenizer.from_pretrained(
        deployment["tokenizer_path"], local_files_only=True, use_fast=True
    )
    subset = sorted(rows, key=lambda row: stable_hash([20261027, "fourarm-repeat", row["question_id"]]))[:16]
    freeze(output / "repeat16.json", subset)
    freeze(
        output / "inference_allocation.json",
        dict(
            target_gpus=os.environ.get("TARGET_GPUS", os.environ["AVAILABLE_GPUS"]),
            allowed_gpus=os.environ["AVAILABLE_GPUS"],
            protocol=PROTOCOL,
        ),
    )
    for phase, questions, repeat in [("main", rows, False), ("repeat", subset, True)]:
        await infer_phase(payload, output / phase, questions, spec, tokenizer, repeat=repeat)
    freeze(
        output / "raw_complete.json",
        dict(
            status="COMPLETE_INFERENCE_ONLY_JUDGING_PENDING",
            payload_sha256=stable_hash(payload),
            protocol=PROTOCOL,
        ),
    )


async def grade_phase(payload, folder, deployment):

    from .grading import grade_response

    work = folder / "evaluations/stage" / payload["label"]
    contract = read(work / "protocol.json")
    rows = read(folder / "inputs/questions.json")
    lookup = {row["question_id"]: row for row in rows}
    records, jobs, keyed = [], [], {}
    if not (work / "complete.json").exists():
        raise ValueError("Inference completion missing")
    for path in sorted((work / "trials").glob("*.json")):
        trial = read(path)
        if trial["protocol_sha256"] != file_hash(work / "protocol.json"):
            raise ValueError("Trial protocol changed")
        value = grade_response(lookup[trial["question_id"]], trial["response"])
        value.update(
            {
                key: trial[key]
                for key in ("question_id", "stream", "seed_index", "seed", "label", "model_identity")
            }
        )
        value["raw_request_hash"] = trial["response"]["request_hash"]
        if value["requires_semantic_judge"] and value["predicted_answer"]:
            key = path.stem
            jobs.append(
                dict(
                    id=key,
                    seed=20261020 + trial["seed_index"],
                    payload=dict(
                        problem=lookup[trial["question_id"]]["problem"],
                        verified_reference=value["expected_answer"],
                        candidate_answer=value["predicted_answer"],
                    ),
                )
            )
            keyed[key] = value
        records.append(value)
    if len(records) != contract["trials"]:
        raise ValueError("Grading trial count differs")
    if jobs:
        judge = deployment.get("judge")
        if not judge or not judge.get("model", {}).get("managed"):
            raise ValueError("Explicit managed judge, frozen prompt and schema required")
        model = dict(judge["model"], tp=2, concurrency=64)
        from .judging import judge as judge_answers

        results = await judge_answers(
            model, folder / "grading", jobs, judge["prompt"], judge["schema"], max_tokens=16384
        )
        for result in results:
            if (
                not result.get("ok")
                or type(result["value"].get("equivalent")) is not bool
                or not result["value"].get("evidence", "").strip()
            ):
                raise ValueError("Unresolved semantic grade")
            value = keyed[result["id"]]
            value.update(
                correct=result["value"]["equivalent"],
                semantic_result=result,
                grading_origin="LOCAL32B_SEMANTIC_EQUIVALENCE_NOT_FORMAL_PROOF",
            )
    for value in records:
        value["correct"] = bool(value["correct"])
        value["strict_correct"] = bool(value["correct"] and value["completed"])
    write_jsonl(folder / "graded_records.jsonl", records)
    freeze(
        folder / "complete.json",
        dict(
            trials=len(records),
            grading_complete=True,
            graded_records_sha256=file_hash(folder / "graded_records.jsonl"),
            protocol_sha256=file_hash(work / "protocol.json"),
        ),
    )
    return records


async def grade(payload, output, deployment):
    from .records import check_records
    from .replay import replay_receipt
    from .wire import audit_evaluation_wire

    questions = verify_payload(payload)
    if read(output / "raw_complete.json")["payload_sha256"] != stable_hash(payload):
        raise ValueError("Raw phase payload differs")
    rows = await grade_phase(payload, output / "main", deployment)
    repeated = await grade_phase(payload, output / "repeat", deployment)
    expected_repeat = read(output / "repeat16.json")
    if {r["question_id"] for r in repeated} != {r["question_id"] for r in expected_repeat} or len(
        repeated
    ) != len(expected_repeat):
        raise ValueError("Replay must cover exactly the frozen question subset")
    check_records(
        rows,
        questions,
        difficulty=payload["kind"] == "difficulty",
        label=payload["label"],
        model_identity=payload["model_identity"],
        measurement_seeds=measurement_seeds(payload),
    )
    replay_receipt(
        output / "main",
        output / "repeat",
        output / "replay_receipt.json",
        expected_count=len(expected_repeat),
    )
    allocation = read(output / "inference_allocation.json")
    replicas = len(gpu_list(allocation["target_gpus"], "TARGET_GPUS"))
    wire = audit_evaluation_wire(output / "main", payload["label"], rows, questions, set(), replicas)
    freeze(output / "actual_wire_audit.json", wire)
    data = {(row["question_id"], row["stream"], row["seed_index"]): row for row in rows}
    streams = point_streams(payload)
    scores = [
        dict(
            question_id=q["question_id"],
            cohort=q["cohort"],
            **{
                stream + "_k": sum(data[q["question_id"], stream, seed]["correct"] for seed in seeds)
                for stream, seeds in streams
            },
        )
        for q in questions
    ]
    freeze(output / "scores.json", scores)
    freeze(
        output / "complete.json",
        dict(
            status="COMPLETE",
            observations=len(rows),
            payload_sha256=file_hash(output / "payload.json"),
            scores_sha256=file_hash(output / "scores.json"),
            graded_records_sha256=file_hash(output / "main/graded_records.jsonl"),
            execution_protocol=PROTOCOL,
        ),
    )


def run_phase(payload, phase, deployment):
    if phase not in {"raw", "grade"}:
        raise ValueError("Phase must be raw or grade")
    from Aevolve.orchestration.deployment import environment

    output = Path(payload["output"])
    with locked(output, "controller.lock"), environment(deployment, phase):
        verify_payload(payload)
        freeze(output / "payload.json", payload)
        marker = output / ("raw_complete.json" if phase == "raw" else "complete.json")
        if marker.exists():
            if phase == "grade":
                from .records import verified_records

                verified_records(output)
            elif read(marker)["payload_sha256"] != stable_hash(payload):
                raise ValueError("Completed raw phase belongs to another payload")
            return
        asyncio.run(
            raw(payload, output, deployment) if phase == "raw" else grade(payload, output, deployment)
        )
