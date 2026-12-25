"""Offline regression of allocation, real HTTP payload construction and phases."""

import json
import os
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import patch

from Aevolve.core.io import atomic_json, freeze, read, stable_hash
from Aevolve.data.generation import GenerationContext
from Aevolve.evaluation.runner import grade_phase, infer_phase, prepare_phase
from Aevolve.inference.identity import checkpoint_fingerprint
from Aevolve.inference.r6_services import configure_resources
from Aevolve.orchestration.deployment import environment
from Aevolve.orchestration.transport import Location, sync_command
from Aevolve.training.allocation import allocation
from Aevolve.training.exports import hf_layout, validate_export_layout


class Tokenizer:
    eos_token_id = 151643

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        text = "".join(row["role"] + ":" + row["content"] + "|" for row in messages)
        text += "assistant:" if add_generation_prompt else "<|im_end|>\n"
        if tokenize:
            return list(range(len(text)))
        return text

    def __call__(self, text, **kwargs):
        end = "<|im_end|>\n"
        prefix = text[: -len(end)]
        return dict(
            input_ids=[ord(c) for c in prefix] + [1000, 1001],
            offset_mapping=[(i, i + 1) for i in range(len(prefix))]
            + [(len(prefix), len(prefix) + 10), (len(prefix) + 10, len(text))],
        )

    def encode(self, text, **kwargs):
        return [1000, 1001]


class AllocationTests(unittest.TestCase):
    def config(self):
        return dict(
            target=dict(model="fixture", max_model_len=32768),
            managed_services=dict(
                enabled=True, target=dict(model_path="/unused", gpu_groups=[[0, 1]], max_model_len=32768)
            ),
        )

    def test_managed_allocation_requires_allowlist(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ValueError, "AVAILABLE_GPUS"):
            configure_resources(self.config(), "target")

    def test_partial_tp_group_never_draws_unlisted_gpu(self):
        with patch.dict(
            os.environ, dict(AVAILABLE_GPUS="2,4,7", TARGET_GPUS="2,4,7", TARGET_TP="2"), clear=True
        ):
            result = configure_resources(self.config(), "target")
        self.assertEqual(result["managed_services"]["target"]["gpu_groups"], [[2, 4]])
        self.assertEqual(result["managed_services"]["target"]["unused_available_gpus"], [7])
        self.assertEqual(result["target"]["api_bases"], ["http://127.0.0.1:8003/v1"])

    def test_outside_gpu_or_incomplete_tp_rejected(self):
        for settings in [dict(TARGET_GPUS="0,2", TARGET_TP="1"), dict(TARGET_GPUS="2", TARGET_TP="2")]:
            with (
                self.subTest(settings=settings),
                patch.dict(os.environ, dict(AVAILABLE_GPUS="2,4", **settings), clear=True),
                self.assertRaises(ValueError),
            ):
                configure_resources(self.config(), "target")

    def test_training_default_is_first_allowed_not_first_subset(self):
        with patch.dict(os.environ, dict(AVAILABLE_GPUS="2,4", TRAIN_GPUS="4"), clear=True):
            with self.assertRaisesRegex(ValueError, "TRAIN_GPU"):
                allocation()
            os.environ["TRAIN_GPU"] = "4"
            self.assertEqual(allocation(), ([2, 4], [4]))

    def test_deployment_phase_restores_environment_and_rejects_escape(self):
        deployment = dict(environment=dict(AVAILABLE_GPUS="2,4", TARGET_GPUS="2", EDITOR_GPUS="2,4"))
        with patch.dict(os.environ, dict(KEEP="yes"), clear=True):
            with environment(deployment, "raw"):
                self.assertEqual(os.environ["AVAILABLE_GPUS"], "2,4")
                self.assertEqual(os.environ["TARGET_TP"], "1")
            self.assertEqual(dict(os.environ), {"KEEP": "yes"})
            with self.assertRaises(ValueError):
                with environment(deployment, "train", training_gpus=[0]):
                    pass


class SharedComponentTests(unittest.TestCase):
    def test_instruct_eos_is_not_replaced_with_math_base_eos(self):
        from Aevolve.data.messages import TARGET_MESSAGE_PROTOCOL
        from Aevolve.training.full_sft import encode_sample

        tokenizer = Tokenizer()
        tokenizer.eos_token_id = 151645
        value = encode_sample(
            tokenizer,
            dict(problem_id="p", problem="Question", teacher_solution="Proof"),
            8192,
            TARGET_MESSAGE_PROTOCOL,
        )
        self.assertEqual(value["labels"][-1], 151645)
        self.assertEqual(value["input_ids"][-1], 151645)
        boundary = next(i for i, v in enumerate(value["labels"]) if v != -100)
        self.assertTrue(all(v == -100 for v in value["labels"][:boundary]))

    def test_base_cli_imports_no_optional_runtime(self):
        source = Path(__file__).resolve().parents[1] / "src"
        code = "import Aevolve.cli,sys; assert not {'torch','pydantic','httpx','numpy','sympy'} & sys.modules.keys()"
        subprocess.run(
            [sys.executable, "-S", "-c", code],
            cwd="/",
            env=dict(os.environ, PYTHONPATH=str(source)),
            check=True,
        )

    def test_immutable_json_and_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "frozen.json"
            freeze(path, dict(a=1))
            with self.assertRaisesRegex(ValueError, "Immutable"):
                freeze(path, dict(a=2))
            with self.assertRaises(ValueError):
                atomic_json(Path(d) / "nan.json", dict(a=float("nan")))
            self.assertEqual(read(path), dict(a=1))

    def test_native_eos_and_prompt_masking_survive_worker_merge(self):
        from Aevolve.data.messages import TARGET_MESSAGE_PROTOCOL
        from Aevolve.training.full_sft import encode_sample

        value = encode_sample(
            Tokenizer(),
            dict(problem_id="p", problem="A question", teacher_solution="A solution"),
            8192,
            TARGET_MESSAGE_PROTOCOL,
        )
        self.assertEqual(value["input_ids"][-1], 151643)
        self.assertEqual(value["labels"][-1], 151643)
        self.assertEqual(value["labels"][0], -100)
        self.assertFalse(value["truncated"])
        with self.assertRaises(ValueError):
            encode_sample(
                Tokenizer(),
                dict(problem_id="p", problem="A question", teacher_solution="A solution"),
                5,
                TARGET_MESSAGE_PROTOCOL,
            )

    def test_safetensors_tied_head_requires_identical_payload(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            header = {
                name: dict(dtype="BF16", shape=[1], data_offsets=[i * 2, i * 2 + 2])
                for i, name in enumerate(["model.embed_tokens.weight", "lm_head.weight"])
            }
            raw = json.dumps(header).encode()
            path = root / "model.safetensors"
            path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x01\x00\x01\x00")
            atomic_json(root / "config.json", dict(tie_word_embeddings=True))
            layout = hf_layout(root, bf16=True)
            validate_export_layout(root, layout, {"model.embed_tokens.weight": [1]})
            path.write_bytes(path.read_bytes()[:-2] + b"\x02\x00")
            with self.assertRaisesRegex(ValueError, "differs"):
                validate_export_layout(root, layout, {"model.embed_tokens.weight": [1]})

    def test_sharded_checkpoint_identity_checks_index(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            atomic_json(root / "config.json", {})
            (root / "model-01.safetensors").write_bytes(b"fixture")
            atomic_json(root / "model.safetensors.index.json", dict(weight_map=dict(x="missing.safetensors")))
            with self.assertRaisesRegex(ValueError, "Missing checkpoint shard"):
                checkpoint_fingerprint(root)

    def test_transport_paths_with_spaces_are_arguments_and_hosts_explicit(self):
        command = sync_command(Location("/local path"), Location("/remote path", "user@host"), ["*.tmp"])
        self.assertIn("/local path/", command)
        self.assertIn("user@host:/remote path/", command)
        with self.assertRaises(ValueError):
            sync_command(Location("/a", "one"), Location("/b", "two"))
        with self.assertRaises(ValueError):
            sync_command(Location("/a"), Location("/b", "-bad"))


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_service_manifest_carries_effective_allocation_and_worker_identity(self):
        from Aevolve.evaluation.runner import model_spec
        from Aevolve.inference.resources import model_phase

        captured = []

        @asynccontextmanager
        async def managed(config, directory):
            captured.append(read(config))
            yield

        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(
                os.environ, dict(AVAILABLE_GPUS="2,4", TARGET_GPUS="2,4", EDITOR_GPUS="2,4"), clear=True
            ),
            patch("Aevolve.inference.resources.managed_target", managed),
        ):
            root = Path(d)
            model = root / "model"
            model.mkdir()
            atomic_json(model / "config.json", {})
            atomic_json(model / "tokenizer_config.json", {})
            (model / "model.safetensors").write_bytes(b"CPU metadata fixture")
            spec = model_spec(dict(model=str(model), label="fixture"), dict(tokenizer_path=str(model)))
            async with model_phase(spec, root / "services", target=True) as effective:
                self.assertEqual(
                    effective["api_bases"], ["http://127.0.0.1:8003/v1", "http://127.0.0.1:8005/v1"]
                )
                self.assertEqual(
                    effective["stable_worker_cls"], "Aevolve.inference.sm120_worker.StableSM120Worker"
                )
                self.assertIn("VLLM_BATCH_INVARIANT", effective["server_environment"])
            self.assertEqual(captured[0]["managed_services"]["target"]["gpu_groups"], [[2], [4]])
            async with model_phase(dict(spec, tp=2), root / "judge", target=False) as effective:
                self.assertEqual(effective["tp"], 2)
                self.assertEqual(len(effective["api_bases"]), 1)
            self.assertEqual(captured[1]["managed_services"]["target"]["gpu_groups"], [[2, 4]])

    def test_complete_raw_grade_replay_publication_pipeline(self):
        import httpx

        from Aevolve.evaluation.records import verified_records
        from Aevolve.evaluation.runner import run_phase
        from Aevolve.protocols.common.pipeline import payload_for
        from Aevolve.protocols.common.spec import StudySpec

        calls = []
        events = []

        @asynccontextmanager
        async def phase(spec, work, **kwargs):
            events.append("start")
            try:
                yield dict(spec, api_bases=["http://127.0.0.1:8003/v1", "http://127.0.0.1:8005/v1"])
            finally:
                events.append("release")

        async def post(http, url, *, json, headers):
            calls.append(json)
            body = dict(
                choices=[dict(message=dict(content="\\boxed{1}"), finish_reason="stop", token_ids=[1, 2])],
                usage=dict(completion_tokens=2),
            )
            return httpx.Response(200, json=body, request=httpx.Request("POST", url))

        def execute(root):
            model = root / "model"
            model.mkdir()
            atomic_json(model / "config.json", {})
            atomic_json(model / "tokenizer_config.json", {})
            (model / "model.safetensors").write_bytes(b"CPU fixture, no tensors")
            questions = root / "questions.json"
            atomic_json(
                questions,
                [
                    dict(
                        question_id="q" + str(i),
                        problem_id="q" + str(i),
                        cohort="arm",
                        problem="Compute " + str(i) + " minus itself plus one.",
                        expected_answer="1",
                    )
                    for i in range(16)
                ],
            )
            spec = StudySpec(
                "fixture",
                root / "run",
                root / "storage",
                ("arm",),
                (1,),
                0,
                "base",
                root / "base",
                "published_point",
                questions,
                root / "scratch",
            )
            payload = payload_for(
                spec, dict(label="arm_E1_difficulty", kind="difficulty", arm="arm", epoch=1), model, questions
            )
            deployment = dict(
                environment=dict(AVAILABLE_GPUS="2,4", TARGET_GPUS="2,4", EDITOR_GPUS="2,4"),
                tokenizer_path=str(model),
            )
            run_phase(payload, "raw", deployment)
            run_phase(payload, "grade", deployment)
            output = Path(payload["output"])
            _, rows = verified_records(output)
            self.assertEqual(len(rows), 256)
            self.assertEqual(read(output / "replay_receipt.json")["status"], "PASS_16_EXACT_TOKEN_REPLAY")
            self.assertEqual(read(output / "actual_wire_audit.json")["observations"], 256)
            self.assertEqual(len(calls), 272)
            run_phase(payload, "grade", deployment)
            self.assertEqual(len(calls), 272)
            self.assertEqual(events, ["start", "release", "start", "release"])

        fake_transformers = types.SimpleNamespace(
            AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **kw: Tokenizer())
        )
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(sys.modules, transformers=fake_transformers),
            patch("Aevolve.inference.resources.model_phase", phase),
            patch.object(httpx.AsyncClient, "post", post),
        ):
            # run_phase owns asyncio.run, just as the synchronous CLI does.
            execute(Path(d))

    async def test_actual_raw_requests_grade_and_wire_audit_without_gpu(self):
        import httpx

        from Aevolve.evaluation.wire import audit_evaluation_wire

        rows = [
            dict(
                question_id="q" + str(i),
                problem_id="q" + str(i),
                cohort="arm",
                problem="Compute " + str(i) + "+1.",
                expected_answer=str(i + 1),
            )
            for i in range(2)
        ]
        payload = dict(
            label="arm_E1_difficulty", kind="difficulty", arm="arm", epoch=1, step=1, model_identity="fixture"
        )
        spec = dict(
            model="fixture-model",
            identity="fixture",
            api_bases=["http://127.0.0.1:8003/v1", "http://127.0.0.1:8005/v1"],
            concurrency=64,
            managed=True,
        )
        calls = []

        @asynccontextmanager
        async def phase(spec, work, **kwargs):
            yield spec

        async def post(http, url, *, json, headers):
            calls.append((url, json))
            answer = "1" if "Compute 0" in json["messages"][1]["content"] else "2"
            body = dict(
                choices=[
                    dict(
                        message=dict(content="Reasoning. \\boxed{" + answer + "}"),
                        finish_reason="stop",
                        token_ids=[1, 2],
                    )
                ],
                usage=dict(completion_tokens=2),
            )
            return httpx.Response(200, json=body, request=httpx.Request("POST", url))

        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(
                os.environ, dict(AVAILABLE_GPUS="2,4", TARGET_GPUS="2,4", EDITOR_GPUS="2,4"), clear=True
            ),
            patch("Aevolve.inference.resources.model_phase", phase),
            patch.object(httpx.AsyncClient, "post", post),
        ):
            folder = Path(d)
            await infer_phase(payload, folder, rows, spec, Tokenizer())
            self.assertEqual(len(calls), 32)
            await infer_phase(payload, folder, rows, spec, Tokenizer())
            self.assertEqual(len(calls), 32)
            records = await grade_phase(payload, folder, {})
            self.assertEqual(len(records), 32)
            self.assertTrue(all(r["correct"] for r in records))
            self.assertEqual({r["stream"] for r in records}, {"calibration", "measurement"})
            wire = audit_evaluation_wire(folder, payload["label"], records, rows, set(), 2)
            self.assertEqual(wire["status"], "PASS_ALL_ACTUAL_HTTP_BODIES_ROUTES_AND_TOKEN_IDS")
            self.assertEqual(wire["distinct_http_responses"], 32)
            records[0]["generated_token_count"] = 3
            with self.assertRaises(AssertionError):
                audit_evaluation_wire(folder, payload["label"], records, rows, set(), 2)

    async def test_preflight_problem_only_and_measured_only_benchmark(self):
        payload = dict(label="benchmark", kind="benchmark", arm="a", epoch=1, step=1)
        rows = [
            dict(
                question_id="q",
                problem="A problem",
                teacher_solution="HIDDEN_SOLUTION",
                expected_answer="HIDDEN_ANSWER",
            )
        ]
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(os.environ, dict(AVAILABLE_GPUS="2", TARGET_GPUS="2", EDITOR_GPUS="2"), clear=True),
        ):
            folder = Path(d)
            _, tasks = prepare_phase(payload, folder, rows, dict(identity="fixture"), Tokenizer())
            self.assertEqual(len(tasks), 8)
            self.assertEqual({t["stream"] for t in tasks}, {"measurement"})
            actual = (folder / "preflight/actual_messages.json").read_text()
            self.assertNotIn("HIDDEN", actual)


class GenerationTests(unittest.IsolatedAsyncioTestCase):
    def context(self):
        demos = [
            dict(
                problem_id="demo" + str(i),
                problem=text,
                skills=["feature"],
                family_id="family" + str(i),
                reviewed=True,
                review_evidence="Reviewed mathematical necessity",
                evidence_origin="REVIEWED",
            )
            for i, text in enumerate(
                ["Count the divisors of an integer.", "Determine a geometric projection."]
            )
        ]
        return GenerationContext(
            demos,
            [],
            [dict(problem_id="eval", problem="Integrate a continuous function.", family_id="eval-family")],
            pool_identity=stable_hash(demos),
        )

    async def test_actual_generation_payload_includes_demos_and_audit(self):
        import httpx

        from Aevolve.inference.client import Client

        bodies = []

        async def post(http, url, *, json, headers):
            bodies.append(json)
            return httpx.Response(
                200,
                json=dict(
                    choices=[
                        dict(
                            message=dict(content='{"problem":"Solve an independent polynomial constraint."}'),
                            finish_reason="stop",
                        )
                    ],
                    usage={},
                ),
                request=httpx.Request("POST", url),
            )

        with tempfile.TemporaryDirectory() as d, patch.object(httpx.AsyncClient, "post", post):
            root = Path(d)
            client = Client(
                dict(model="fixture", identity="fixture", api_bases=["http://fixture/v1"]), root / "calls"
            )
            result = await self.context().generate_candidate(
                client, "feature", 42, "Create one problem as JSON.", root / "candidate.json"
            )
            actual = bodies[0]["messages"]
            self.assertIn("numerical templates", actual[0]["content"])
            user = json.loads(actual[1]["content"])
            self.assertEqual(len(user["demonstrations"]), 2)
            self.assertTrue(all(set(row) == {"problem"} for row in user["demonstrations"]))
            self.assertEqual(result["provenance"]["reference_scope"], dict(demo=2, evaluation=1))
            self.assertIn("REQUIRES_INDEPENDENT", result["status"])

    async def test_batch_and_round_dedup_and_family_checks(self):
        context = self.context()
        candidate = dict(
            problem_id="p", problem="Solve an independent polynomial constraint.", family_id="fresh"
        )
        self.assertTrue(context.screen(candidate)["eligible"])
        with self.assertRaises(ValueError):
            context.admit(candidate, dict(status="PASS"))
        context.admit(candidate, dict(status="PASS_MATHEMATICAL_AND_FAMILY_REVIEW", evidence="Checked"))
        self.assertFalse(context.screen(candidate)["eligible"])
        context.commit_round()
        self.assertFalse(context.screen(candidate)["eligible"])
        changed = dict(candidate, problem="Find a distant combinatorial invariant.")
        self.assertFalse(context.screen(changed)["eligible"])

    async def test_pool_identity_and_evaluation_overlap_rejected(self):
        with self.assertRaisesRegex(ValueError, "identity"):
            GenerationContext([], [], [], pool_identity="changed")
        row = dict(problem_id="x", problem="An identical protected question.", family_id="f")
        with self.assertRaisesRegex(ValueError, "overlap"):
            GenerationContext([row], [], [row], pool_identity=stable_hash([row]))

    async def test_demo_pool_cannot_change_after_freeze(self):
        context = self.context()
        context.demos[0]["problem"] = "Changed"
        with self.assertRaisesRegex(ValueError, "changed"):
            context.request("feature", 42, "Generate")


if __name__ == "__main__":
    unittest.main()
