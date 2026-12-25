"""Behavioral checks of resumable authoring, feedback and proof reconstruction."""

import json
import os
import sys
import tempfile
import types
import unittest
from contextlib import asynccontextmanager
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from test_shared_execution import Tokenizer
from test_weakness import contract, trials

from Aevolve.authoring.tasks import AuthoringBank
from Aevolve.authoring.transport import WaitingForAuthor, author, request, submit
from Aevolve.core.io import atomic_json, file_hash, read, stable_hash, write_jsonl
from Aevolve.data.rewrite import FLAGS, reconstruct
from Aevolve.evaluation.fixed_grid import numerical_signature
from Aevolve.inference.identity import checkpoint_fingerprint
from Aevolve.protocols.weakness.loop import Experiment, load_config

REPO = Path(__file__).resolve().parents[1]


def demos():
    return [
        dict(
            problem_id="d" + str(i),
            problem=p,
            family_id="family" + str(i),
            skills=["a"],
            reviewed=True,
            review_evidence="Reviewed statement and skill necessity",
            teacher_solution="DEMO_SECRET",
        )
        for i, p in enumerate(
            [
                "Find the area of a triangle from its three side lengths.",
                "Count binary strings that contain exactly two adjacent equal symbols.",
            ]
        )
    ]


def response(task, index=0):
    statements = [
        "Determine the least positive period of an explicitly defined rational recurrence.",
        "Find the number of lattice points inside a constrained quadratic region.",
        "A tournament has specified outdegree parity. Determine the feasible vertex counts.",
    ]
    return dict(
        task_hash=task["task_hash"],
        problem=statements[index % 3] + " Label " + task["task_hash"][:8],
        expected_answer="1",
        teacher_solution="A complete current proof yields 1.",
        family_id="new" + str(index),
        rewrite_rationale="Changed the objects, condition-goal structure and reasoning dependencies.",
        leaf_necessity="The specified leaf is needed to determine the answer.",
        difficulty_hypothesis="K16 must measure this.",
    )


class OfflineOperations:
    """Only hardware boundaries are substituted; controller and export audits run."""

    def __init__(self, root):
        self.root = root
        self.probes = []
        self.scopes = []
        self.trains = 0

    def evaluate(self, model, questions, path, *, label, seeds, kind):
        identity = checkpoint_fingerprint(Path(model))
        if kind == "probe":
            self.probes.append(deepcopy(questions))
            value = 0 if len(self.probes) == 1 else 0.5
        else:
            value = 0.125 if label == "E5" else 0.0625
        return {q["question_id"]: value for q in questions}, dict(
            model_identity=identity, numerical_signature=numerical_signature(contract(identity))
        )

    def attribute(self, *args):
        raise AssertionError("Frozen labels should be used")

    def deduplicate(self, rows, references, directory, cache):
        self.scopes.append({r["scope"] for r in references})
        return dict(kept=rows, decisions=[dict(problem_id=r["problem_id"], passed=True) for r in rows])

    def rewrite(self, rows, directory, model, prompts):
        self.rewritten = deepcopy(rows)
        return [
            dict(
                r, teacher_solution="Fresh COMMON proof. \\boxed{1}", clean_verifier={k: True for k in FLAGS}
            )
            for r in rows
        ]

    def train(self, spec, template):
        self.trains += 1
        self.spec = spec
        rows = read(spec.verified)
        assert all(r["teacher_solution"].startswith("Fresh COMMON") for r in rows)
        folder = self.root / "final"
        questions = read(spec.questions)
        identity = "trained"
        atomic_json(folder / "inputs/questions.json", questions)
        protocol = dict(contract(identity), questions_sha256=file_hash(folder / "inputs/questions.json"))
        atomic_json(folder / "protocol.json", protocol)
        records = trials(questions, spec.seed_indices, identity)
        write_jsonl(folder / "graded_records.jsonl", records)
        atomic_json(
            folder / "complete.json",
            dict(
                grading_complete=True,
                trials=len(records),
                protocol_sha256=file_hash(folder / "protocol.json"),
                graded_records_sha256=file_hash(folder / "graded_records.jsonl"),
            ),
        )
        return folder, "trained-model"


class LoopTests(unittest.TestCase):
    def setup_experiment(self, root):
        cfg = read(REPO / "configs/experiments/weakness_loop.json")
        cfg["evaluation"]["counts"] = {"math500": 500, "omni600": 600}
        cfg["generation"].update(target=1, batch_size=1, max_rounds=2, max_skills=1)
        cfg["author"].update(mode="mailbox", batch_size=1, concurrency=1)
        cfg["prompts"] = str(REPO / "configs/prompts/common_rewrite.json")
        cfg["inputs"] = {k: "data/" + k + ".json" for k in cfg["inputs"]}
        for name in ("BASE", "E5"):
            model = root / cfg["models"][name]
            atomic_json(model / "config.json", {})
            (model / "model.safetensors").write_bytes(name.encode())
        atomic_json(
            root / cfg["training"]["template"],
            dict(model_identity=checkpoint_fingerprint(root / cfg["models"]["E5"])),
        )
        questions = [
            dict(question_id=f"{c}_{i}", cohort=c, problem=f"Protected {c} question {i}", expected_answer="1")
            for c, n in cfg["evaluation"]["counts"].items()
            for i in range(n)
        ]
        pool = [
            dict(
                problem_id="anchor",
                problem="An internal anchor about finite group actions.",
                expected_answer="1",
            )
        ]
        inputs = dict(
            questions=questions,
            tree=dict(leaves=["a"], nodes={"a": dict(path=["Math", "Family", "a"])}),
            labels=[dict(question_id=q["question_id"], required_leaf_skill_ids=["a"]) for q in questions],
            training_pool=pool,
            pool_labels=[dict(question_id="anchor", required_leaf_skill_ids=["a"])],
            demos=demos(),
        )
        for name, value in inputs.items():
            atomic_json(root / cfg["inputs"][name], value)
        atomic_json(root / "config.json", cfg)
        return load_config(root / "config.json", root)

    def fill_mailbox(self, root, index):
        tasks = {p.stem: read(p) for p in (root / "authoring/tasks").glob("*.json")}
        mailbox = root / "authoring/mailbox"
        for p in (mailbox / "requests").glob("*.json"):
            req = read(p)
            if (mailbox / "replies" / (stable_hash(req["key"]) + ".json")).exists():
                continue
            tasks_payload = json.loads(req["prompt"].split("\n", 2)[2].strip())
            values = [response(tasks[t["task_hash"]], index) for t in tasks_payload]
            submit(
                mailbox,
                req["key"],
                dict(request_hash=req["request_hash"], author="TEST_AUTHOR", value=dict(candidates=values)),
            )

    def test_complete_loop_pauses_resumes_revises_and_trains_latest_proofs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = self.setup_experiment(root)
            ops = OfflineOperations(root)
            exp = Experiment(cfg, {}, operations=ops)
            self.assertEqual(exp.run()["stage"], "WAITING_AUTHOR")
            self.assertFalse(ops.probes)
            self.fill_mailbox(exp.root, 0)
            self.assertEqual(exp.run()["stage"], "WAITING_AUTHOR")
            revision = read(exp.root / "rounds/round_01/tasks.json")[0]
            self.assertEqual(revision["feedback"]["measurement"]["hits"], 0)
            self.assertIsNotNone(revision["previous"])
            self.assertNotIn("DEMO_SECRET", json.dumps(revision["messages"]))
            self.fill_mailbox(exp.root, 1)
            self.assertEqual(exp.run()["stage"], "COMPLETE")
            self.assertEqual(len(ops.probes), 2)
            self.assertEqual(ops.trains, 1)
            self.assertTrue(ops.rewritten[0]["revision_of"])
            self.assertEqual(ops.rewritten[0]["upstream"]["hits"], 8)
            self.assertTrue({"demo", "anchor", "historical_pool", "evaluation"} <= ops.scopes[0])
            self.assertEqual(read(exp.root / "report.json")["arms"]["TRAINED"]["combined_500_600"], 0.5)
            self.assertTrue((exp.root / "next_round_feedback.json").exists())
            exp.run()
            self.assertEqual(ops.trains, 1)

    def test_changed_frozen_source_refuses_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = self.setup_experiment(root)
            exp = Experiment(cfg, {}, operations=OfflineOperations(root))
            exp.run()
            rows = read(cfg["inputs"]["questions"])
            rows[0]["expected_answer"] = "2"
            atomic_json(cfg["inputs"]["questions"], rows)
            with self.assertRaisesRegex(ValueError, "Immutable"):
                exp.run()

    def test_exhausted_generation_does_not_start_training(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = self.setup_experiment(root)
            cfg["generation"]["max_rounds"] = 1
            ops = OfflineOperations(root)
            exp = Experiment(cfg, {}, operations=ops)
            exp.run()
            self.fill_mailbox(exp.root, 0)
            self.assertEqual(exp.run()["stage"], "GENERATION_BUDGET_EXHAUSTED")
            self.assertEqual(ops.trains, 0)
            self.assertFalse((exp.root / "complete.json").exists())


class AuthorTests(unittest.TestCase):
    def test_model_identity_ignores_hidden_download_cache_but_binds_pooling_config(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            atomic_json(root / "config.json", {})
            (root / "model.safetensors").write_bytes(b"fixture")
            atomic_json(root / "1_Pooling/config.json", dict(pooling_mode_mean_tokens=False))
            identity = checkpoint_fingerprint(root)
            atomic_json(root / ".cache/huggingface/trees/download.json", dict(unrelated="cache"))
            (root / ".cache/huggingface/trees/download.json").chmod(0)
            self.assertEqual(checkpoint_fingerprint(root), identity)
            atomic_json(root / "1_Pooling/config.json", dict(pooling_mode_mean_tokens=True))
            self.assertNotEqual(checkpoint_fingerprint(root), identity)

    def test_stale_reply_and_obvious_copy_rejected_but_family_diagnostic_only(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            anchor = dict(
                problem_id="anchor", problem="A finite group acts faithfully on a set.", family_id="new0"
            )
            bank = AuthoringBank(root, demos(), [anchor], [], [anchor])
            task = bank.task(anchor, dict(skill_id="a"), [0, 0], 42)
            value = response(task)
            with self.assertRaises(ValueError):
                bank.submit(task, dict(value, task_hash="stale"), author_evidence={})
            row = bank.submit(task, value, author_evidence={})
            screen, _ = bank.screen(row)
            self.assertTrue(screen["passed"])
            self.assertTrue(screen["family_hits"])
            task2 = bank.task(anchor, dict(skill_id="a"), [0, 1], 43)
            row2 = bank.submit(task2, dict(response(task2, 1), problem=anchor["problem"]), author_evidence={})
            self.assertFalse(bank.screen(row2)[0]["passed"])
            self.assertEqual(bank.screen(row)[0], screen)

    def test_mailbox_validates_schema_hash_and_reuses_committed_reply(self):
        schema = dict(
            type="object",
            properties=dict(answer=dict(type="string")),
            required=["answer"],
            additionalProperties=False,
        )
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(WaitingForAuthor):
                author(d, "one", "prompt", schema, dict(mode="mailbox"), thread_key="a")
            _, req = request(d, "one", "prompt", schema)
            with self.assertRaises(ValueError):
                submit(d, "one", dict(request_hash="wrong", author="reviewer", value=dict(answer="ok")))
            submit(
                d, "one", dict(request_hash=req["request_hash"], author="reviewer", value=dict(answer="ok"))
            )
            self.assertEqual(
                author(d, "one", "prompt", schema, dict(mode="mailbox"), thread_key="a"), dict(answer="ok")
            )


class ModelBoundaryTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_structured_batch_context_routing_and_cache(self):
        import httpx

        from Aevolve.inference.batch import batch, batch_groups

        calls = []
        events = []

        @asynccontextmanager
        async def phase(spec, work, **kwargs):
            events.append("start")
            try:
                yield spec
            finally:
                events.append("release")

        async def post(http, url, *, json, headers):
            calls.append(json)
            return httpx.Response(
                200,
                json=dict(choices=[dict(message=dict(content='{"ok":true}'), finish_reason="stop")]),
                request=httpx.Request("POST", url),
            )

        spec = dict(
            model="fixture",
            identity="fixture",
            managed=True,
            checkpoint_path="/fixture",
            api_bases=["http://127.0.0.1:8001/v1"],
            concurrency=2,
            tp=2,
        )
        schema = dict(
            type="object",
            properties=dict(ok=dict(type="boolean")),
            required=["ok"],
            additionalProperties=False,
        )
        jobs = [dict(id="j", seed=1, payload=dict(problem="A mathematical problem"))]
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(os.environ, dict(AVAILABLE_GPUS="2,3", EDITOR_GPUS="2,3", EDITOR_TP="2")),
            patch("Aevolve.inference.timing.model_phase", phase),
            patch.object(httpx.AsyncClient, "post", post),
        ):
            root = Path(d)
            result = await batch(spec, root / "single", jobs, "Return a verdict.", schema)
            self.assertTrue(result[0]["ok"])
            await batch(spec, root / "single", jobs, "Return a verdict.", schema)
            self.assertEqual(len(calls), 1)
            groups = {name: dict(jobs=jobs, prompt="Verdict " + name, schema=schema) for name in ("a", "b")}
            result = await batch_groups(spec, root / "groups", groups)
            self.assertTrue(all(r[0]["ok"] for r in result.values()))
            self.assertEqual(len(calls), 3)
            self.assertEqual(events, ["start", "release", "start", "release"])
            receipt = read(next((root / "single/timing").glob("*.json")))
            self.assertEqual(receipt["physical_gpu_count"], 2)
            self.assertEqual(receipt["status"], "COMPLETE")

    async def test_embedding_uses_real_client_batches_and_cache(self):
        import httpx

        from Aevolve.data.embedding import deduplicate

        calls = []

        async def post(http, url, *, json: dict, headers):
            body = json
            calls.append(body)
            table = {"reference": [1.0, 0.0], "copy": [0.999, 0.001], "novel": [0.0, 1.0]}
            return httpx.Response(
                200,
                json=dict(data=[dict(index=i, embedding=table[t]) for i, t in enumerate(body["input"])]),
                request=httpx.Request("POST", url),
            )

        @asynccontextmanager
        async def phase(spec, work, **kwargs):
            yield spec

        with patch.object(httpx.AsyncClient, "post", post):
            with tempfile.TemporaryDirectory() as d, patch("Aevolve.inference.resources.model_phase", phase):
                root = Path(d)
                spec = dict(
                    model="embed",
                    identity="embedding-v1",
                    managed=False,
                    api_bases=["http://test/v1"],
                    concurrency=4,
                )
                rows = [dict(problem_id=p, problem=p) for p in ("copy", "novel")]
                refs = [dict(problem="reference")]
                result = await deduplicate(rows, refs, spec, root / "run", cache=root / "cache")
                self.assertEqual([r["problem_id"] for r in result["kept"]], ["novel"])
                count = len(calls)
                await deduplicate(rows, refs, spec, root / "run", cache=root / "cache")
                self.assertEqual(len(calls), count)
                await deduplicate(rows, refs, spec, root / "run2", cache=root / "cache")
                self.assertEqual(len(calls), count)
                with self.assertRaises(ValueError):
                    await deduplicate(
                        rows, refs, dict(spec, identity="v2"), root / "run", cache=root / "cache"
                    )

    async def test_common_uses_latest_proof_and_repairs_only_failed_candidate(self):
        calls = []

        async def batch(model, work, jobs, prompt, schema, **kwargs):
            calls.append((str(work), deepcopy(jobs)))
            if str(work).endswith("rewrite"):
                return [
                    dict(
                        id=j["id"],
                        ok=True,
                        value=dict(
                            difficulty="MEDIUM",
                            clean_solution="Fresh independently checked argument.",
                            final_answer="1",
                        ),
                    )
                    for j in jobs
                ]
            attempt = int(Path(work).parent.name.split("_")[-1])
            return [
                dict(
                    id=j["id"],
                    ok=True,
                    value={
                        **{k: attempt > 0 or j["id"] == "a" for k in FLAGS},
                        "critical_error": None if attempt else "Repair a logical gap",
                    },
                )
                for j in jobs
            ]

        @asynccontextmanager
        async def reuse():
            yield

        with (
            tempfile.TemporaryDirectory() as d,
            patch("Aevolve.inference.batch.batch", batch),
            patch("Aevolve.inference.resources.reuse_model_services", reuse),
        ):
            rows = [
                dict(
                    problem_id=p,
                    problem="A new problem " + p,
                    expected_answer="1",
                    teacher_solution="LATEST_PROOF",
                    final="STALE_PROOF",
                    upstream=dict(K=16, hits=8),
                )
                for p in "ab"
            ]
            model = dict(identity="teacher")
            result = await reconstruct(
                rows, model, model, d, Tokenizer(), dict(rewrite="rewrite", verify="verify")
            )
            self.assertTrue(
                all("LATEST_PROOF" == j["payload"]["teacher_final_solution_evidence"] for j in calls[0][1])
            )
            self.assertEqual([j["id"] for j in calls[2][1]], ["b"])
            self.assertEqual([r["clean_attempt"] for r in result], [0, 1])
            self.assertTrue(all(r["teacher_solution"].endswith("\\boxed{1}") for r in result))
            self.assertEqual(result[0]["upstream"], rows[0]["upstream"])
            count = len(calls)
            await reconstruct(rows, model, model, d, Tokenizer(), dict(rewrite="rewrite", verify="verify"))
            self.assertEqual(len(calls), count)

    async def test_malformed_judge_repairs_without_resampling_valid_items(self):
        from Aevolve.evaluation.judging import judge

        calls = []

        async def batch(model, work, jobs, prompt, schema, **kwargs):
            calls.append(deepcopy(jobs))
            attempt = len(calls) - 1
            return [
                dict(
                    id=j["id"],
                    ok=attempt > 0 or j["id"] == "good",
                    value=dict(equivalent=True, evidence="Equivalent."),
                )
                for j in jobs
            ]

        with tempfile.TemporaryDirectory() as d, patch("Aevolve.inference.batch.batch", batch):
            result = await judge({}, d, [dict(id=p, seed=5) for p in ("good", "bad")], "judge", {})
            self.assertEqual([j["id"] for j in calls[1]], ["bad"])
            self.assertEqual(calls[1][0]["seed"], 1014)
            self.assertEqual([r["judge_attempt"] for r in result], [0, 1])

    async def test_failed_common_answer_never_falls_back_to_original(self):
        async def batch(model, work, jobs, prompt, schema, **kwargs):
            self.assertTrue(str(work).endswith("rewrite"))
            return [
                dict(
                    id=j["id"],
                    ok=True,
                    value=dict(difficulty="MEDIUM", clean_solution="Wrong answer.", final_answer="2"),
                )
                for j in jobs
            ]

        with tempfile.TemporaryDirectory() as d, patch("Aevolve.inference.batch.batch", batch):
            rows = [
                dict(
                    problem_id="a",
                    problem="Compute 1.",
                    expected_answer="1",
                    teacher_solution="Original valid proof",
                )
            ]
            with self.assertRaisesRegex(RuntimeError, "COMMON proof repair"):
                await reconstruct(
                    rows,
                    dict(identity="t"),
                    dict(identity="v"),
                    d,
                    Tokenizer(),
                    dict(rewrite="r", verify="v"),
                    max_attempts=1,
                )
            self.assertFalse((Path(d) / "verified.json").exists())

    async def test_common_drop_failed_preserves_good_rows_and_replays_cache(self):
        calls = []

        async def batch(model, work, jobs, prompt, schema, **kwargs):
            calls.append([j["id"] for j in jobs])
            if str(work).endswith("rewrite"):
                return [
                    dict(
                        id=j["id"],
                        ok=True,
                        value=dict(
                            difficulty="HARD",
                            clean_solution="Complete proof.",
                            final_answer="1" if j["id"] == "good" else "2",
                        ),
                    )
                    for j in jobs
                ]
            return [
                dict(id=j["id"], ok=True, value={**{k: True for k in FLAGS}, "critical_error": None})
                for j in jobs
            ]

        @asynccontextmanager
        async def reuse():
            yield

        with (
            tempfile.TemporaryDirectory() as d,
            patch("Aevolve.inference.batch.batch", batch),
            patch("Aevolve.inference.resources.reuse_model_services", reuse),
        ):
            rows = [
                dict(problem_id=p, problem="Compute 1.", expected_answer="1", teacher_solution="Source proof")
                for p in ["good", "bad"]
            ]
            args = (
                rows,
                dict(identity="t"),
                dict(identity="t"),
                d,
                Tokenizer(),
                dict(rewrite="r", verify="v"),
            )
            result = await reconstruct(*args, max_attempts=2, drop_failed=True)
            self.assertEqual([r["problem_id"] for r in result], ["good"])
            self.assertEqual(calls, [["good", "bad"], ["good"], ["bad"]])
            self.assertEqual(read(Path(d) / "rejected.json")[0]["problem_id"], "bad")
            count = len(calls)
            self.assertEqual(await reconstruct(*args, max_attempts=2, drop_failed=True), result)
            self.assertEqual(len(calls), count)


class ProbeTests(unittest.TestCase):
    def test_attribution_sends_supported_schema_and_problem_only_payload(self):
        import httpx

        from Aevolve.protocols.weakness.operations import Operations

        calls = []

        @asynccontextmanager
        async def phase(spec, work, **kwargs):
            yield dict(spec, api_bases=["http://127.0.0.1:8001/v1"])

        async def post(http, url, *, json, headers):
            calls.append(json)
            self.assertNotIn("uniqueItems", str(json["response_format"]))
            self.assertEqual(
                set(__import__("json").loads(json["messages"][1]["content"])), {"problem", "tree"}
            )
            return httpx.Response(
                200,
                json=dict(
                    choices=[
                        dict(
                            message=dict(
                                content='{"required_leaf_skill_ids":["a"],"evidence":"Necessary arithmetic."}'
                            ),
                            finish_reason="stop",
                        )
                    ]
                ),
                request=httpx.Request("POST", url),
            )

        with (
            tempfile.TemporaryDirectory() as d,
            patch("Aevolve.inference.timing.model_phase", phase),
            patch.object(httpx.AsyncClient, "post", post),
        ):
            root = Path(d)
            model = root / "model"
            atomic_json(model / "config.json", {})
            (model / "model.safetensors").write_bytes(b"fixture")
            deployment = dict(
                environment=dict(AVAILABLE_GPUS="2,3"),
                roles=dict(labeler=dict(model="labeler", managed=True, checkpoint_path=str(model), tp=2)),
            )
            rows = Operations(deployment, {}).attribute(
                [dict(question_id="q", problem="Compute 2+2.", correct=False)],
                dict(leaves=["a"], nodes={"a": dict(path=["Math", "Family", "a"])}),
                root / "labels",
            )
            self.assertEqual(rows[0]["required_leaf_skill_ids"], ["a"])
            self.assertEqual(len(calls), 2)

    def test_small_k16_probe_runs_shared_raw_grade_and_exact_replay(self):
        import httpx

        from Aevolve.protocols.weakness.operations import Operations

        calls = []

        @asynccontextmanager
        async def phase(spec, work, **kwargs):
            yield dict(spec, api_bases=["http://127.0.0.1:8003/v1"])

        async def post(http, url, *, json, headers):
            calls.append(json)
            return httpx.Response(
                200,
                json=dict(
                    choices=[
                        dict(message=dict(content="\\boxed{1}"), finish_reason="stop", token_ids=[1, 2])
                    ],
                    usage=dict(completion_tokens=2),
                ),
                request=httpx.Request("POST", url),
            )

        fake = types.SimpleNamespace(
            AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **kw: Tokenizer())
        )
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(sys.modules, transformers=fake),
            patch("Aevolve.inference.resources.model_phase", phase),
            patch.object(httpx.AsyncClient, "post", post),
        ):
            root = Path(d)
            model = root / "model"
            atomic_json(model / "config.json", {})
            atomic_json(model / "tokenizer_config.json", {})
            (model / "model.safetensors").write_bytes(b"fixture")
            deployment = dict(
                tokenizer_path=str(model),
                environment=dict(AVAILABLE_GPUS="2", TARGET_GPUS="2", EDITOR_GPUS="2"),
            )
            ops = Operations(deployment, {"math500": 500, "omni600": 600})
            questions = [
                dict(
                    question_id="q" + str(i),
                    problem="Compute " + str(i) + " minus itself plus one.",
                    expected_answer="1",
                    cohort="candidate",
                )
                for i in range(2)
            ]
            # grade's managed TP2 requirement applies even when exact scalar answers need no judge.
            deployment["environment"].update(AVAILABLE_GPUS="2,3", EDITOR_GPUS="2,3")
            rates, binding = ops.evaluate(
                str(model), questions, root / "probe", label="probe", seeds=list(range(16)), kind="probe"
            )
            self.assertEqual(rates, {"q0": 1.0, "q1": 1.0})
            self.assertEqual(len(calls), 34)
            self.assertEqual(read(root / "probe/replay_receipt.json")["status"], "PASS_EXACT_TOKEN_REPLAY")
            self.assertEqual(read(root / "probe/replay_receipt.json")["compared"], 2)
            ops.evaluate(
                str(model), questions, root / "probe", label="probe", seeds=list(range(16)), kind="probe"
            )
            self.assertEqual(len(calls), 34)


if __name__ == "__main__":
    unittest.main()
