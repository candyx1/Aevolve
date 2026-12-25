"""Fixed-grid, evidence reuse and portable weakness-budget regressions."""

import os
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from test_shared_execution import Tokenizer

from Aevolve.core.io import atomic_json, file_hash, jsonl, read, write_jsonl
from Aevolve.evaluation.fixed_grid import (
    component_scores,
    paired_contrast,
    read_export,
    validate_grid,
)
from Aevolve.evaluation.payloads import build_payload, verify_payload
from Aevolve.evaluation.sampling import measurement_seeds, point_tasks
from Aevolve.inference.identity import checkpoint_fingerprint
from Aevolve.protocols.weakness.pipeline import PROOF_FLAGS, audit_inputs, prepare
from Aevolve.protocols.weakness.skills import leaf_comparison
from Aevolve.protocols.weakness.spec import load_spec
from Aevolve.training.coverage import audit_coverage

REPO = Path(__file__).resolve().parents[1]


def contract(identity):
    return dict(
        model=dict(
            identity=identity,
            numerical_protocol="fixture",
            worker_sha256="worker",
            guard_sha256="guard",
            stable_adapter_sha256="adapter",
            hf_overrides={},
            max_model_len=32768,
            max_tokens=16384,
            enforce_eager=True,
            enable_prefix_caching=False,
        ),
        temperature=0.7,
        top_p=0.95,
        max_new_tokens=16384,
        max_model_length=32768,
        seed_formula="20261020+seed_index*1000003",
    )


def trials(questions, seeds, identity="model"):
    return [
        dict(
            question_id=q["question_id"],
            cohort=q["cohort"],
            seed_index=s,
            seed=20261020 + s * 1000003,
            stream="measurement",
            model_identity=identity,
            expected_answer=q["expected_answer"],
            correct=bool(s % 2),
            raw_request_hash="request",
            raw_response_sha256="response",
            generated_token_ids_sha256="tokens",
        )
        for q in questions
        for s in seeds
    ]


class FixedGridTests(unittest.TestCase):
    def setUp(self):
        self.questions = [
            dict(question_id="m", cohort="math500", problem="M", expected_answer="1"),
            dict(question_id="o", cohort="omni600", problem="O", expected_answer="2"),
        ]
        self.seeds = list(range(8, 24))

    def test_k16_has_exact_slots_and_replays_last_slot_without_greedy(self):
        payload = dict(kind="benchmark", seed_indices=self.seeds)
        jobs = point_tasks(self.questions, payload)
        self.assertEqual(len(jobs), 32)
        self.assertEqual({r["seed_index"] for r in jobs}, set(self.seeds))
        self.assertTrue(all(r["stream"] == "measurement" and not r["greedy"] for r in jobs))
        self.assertEqual({r["seed_index"] for r in point_tasks(self.questions, payload, repeat=True)}, {23})
        self.assertEqual(measurement_seeds(dict(kind="benchmark")), list(range(8, 16)))
        for bad in [[], [8, 8], [9, 8], [-1], [True]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                point_tasks(self.questions, dict(payload, seed_indices=bad))
        with self.assertRaises(ValueError):
            point_tasks([dict(self.questions[0], evaluation_role="benchmark")], payload)

    def test_missing_duplicate_wrong_gold_model_seed_and_physical_provenance_rejected(self):
        rows = trials(self.questions, self.seeds)
        self.assertEqual(
            validate_grid(rows, self.questions, self.seeds, model_identity="model"), {"m": 0.5, "o": 0.5}
        )
        cases = [rows[:-1], rows[:-1] + [rows[0]]]
        for changes in [
            dict(expected_answer="wrong"),
            dict(model_identity="other"),
            dict(seed=0),
            dict(cohort="utility"),
            dict(correct="false"),
            dict(raw_request_hash=""),
        ]:
            cases.append([dict(rows[0], **changes)] + rows[1:])
        for changed in cases:
            with self.subTest(changed=changed[0]), self.assertRaises(ValueError):
                validate_grid(changed, self.questions, self.seeds, model_identity="model")

    def test_weights_and_paired_bootstrap_are500_to600_even_for_balanced_questions(self):
        initial = {"m": 0.0, "o": 0.0}
        later = {"m": 1.0, "o": 0.0}
        self.assertAlmostEqual(component_scores(later, self.questions)["combined_500_600"], 5 / 11)
        result = paired_contrast(later, initial, self.questions, draws=100)
        self.assertAlmostEqual(result["delta_pp"], 500 / 11)
        for endpoint in result["paired_stratified_question_bootstrap_ci95_pp"]:
            self.assertAlmostEqual(endpoint, 500 / 11)
        result = paired_contrast(later, later, self.questions, draws=100)
        self.assertEqual(result["paired_stratified_question_bootstrap_ci95_pp"], [0.0, 0.0])

    def test_historical_export_is_hash_bound_and_keeps_old_evidence_identity(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            atomic_json(root / "inputs/questions.json", self.questions)
            protocol = contract("model")
            protocol["questions_sha256"] = file_hash(root / "inputs/questions.json")
            atomic_json(root / "protocol.json", protocol)
            write_jsonl(root / "graded_records.jsonl", trials(self.questions, self.seeds))
            atomic_json(
                root / "complete.json",
                dict(
                    grading_complete=True,
                    trials=32,
                    protocol_sha256=file_hash(root / "protocol.json"),
                    graded_records_sha256=file_hash(root / "graded_records.jsonl"),
                ),
            )
            rates, binding = read_export(root, self.questions, self.seeds)
            self.assertEqual(rates, {"m": 0.5, "o": 0.5})
            self.assertEqual(binding["independently_new_observations"], 0)
            self.assertEqual(binding["layout"], "historical_export")
            atomic_json(root / "protocol.json", dict(protocol, top_p=0.8))
            with self.assertRaisesRegex(ValueError, "hashes changed"):
                read_export(root, self.questions, self.seeds)

    def test_overlapping_skill_support_counts_questions_and_keeps_unobserved_leaves(self):
        tree = dict(leaves=["a", "b", "c"], nodes={s: dict(path=["Math", "Family", s]) for s in "abc"})
        labels = [
            dict(question_id="m", required_leaf_skill_ids=["a", "b"]),
            dict(question_id="o", required_leaf_skill_ids=["a"]),
        ]
        rows = leaf_comparison(
            self.questions,
            tree,
            labels,
            {"E5": {"m": 0.0, "o": 0.5}, "new": {"m": 0.5, "o": 0.5}},
            min_questions=2,
        )
        self.assertEqual([r["n_questions"] for r in rows], [2, 1, 0])
        self.assertTrue(rows[0]["weakness_review_candidate"])
        self.assertIsNone(rows[2]["accuracies"]["new"])
        labels[0]["required_leaf_skill_ids"].append("invented")
        with self.assertRaises(ValueError):
            leaf_comparison(self.questions, tree, labels, {"E5": {"m": 0.0, "o": 0.5}})

    def test_payload_expansion_is_explicit_and_source_bound(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            model = root / "model"
            atomic_json(model / "config.json", {})
            (model / "model.safetensors").write_bytes(b"metadata fixture")
            questions = root / "questions.json"
            rows = [
                dict(question_id=f"{c}_{i}", cohort=c, problem=str(i), expected_answer="1")
                for c in ("math500", "omni600")
                for i in range(1500)
            ]
            atomic_json(questions, rows)
            point = dict(label="final", arm="arm", epoch=15, kind="benchmark")
            payload = build_payload(
                point,
                model,
                questions,
                root / "out",
                benchmark_counts={"math500": 1500, "omni600": 1500},
                seed_indices=self.seeds,
            )
            self.assertEqual(len(verify_payload(payload)), 3000)
            with self.assertRaises(ValueError):
                verify_payload(build_payload(point, model, questions, root / "other"))
            self.assertFalse((root / "out").exists())


class WeaknessPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        config = read(REPO / "configs/experiments/weakness_common805_15epochs.json")
        config["sample_count"] = 2
        config["evaluation"]["counts"] = {"math500": 500, "omni600": 600}
        self.path = self.root / "study.json"
        atomic_json(self.path, config)
        self.spec = load_spec(self.path, workspace=self.root)
        questions = [
            dict(question_id=f"{c}_{i}", cohort=c, problem=f"{c} protected problem {i}", expected_answer="1")
            for c, n in config["evaluation"]["counts"].items()
            for i in range(n)
        ]
        atomic_json(self.spec.questions, questions)
        self.tree = dict(leaves=["a"], nodes={"a": dict(path=["Math", "Family", "a"])})
        atomic_json(self.spec.tree, self.tree)
        write_jsonl(
            self.spec.labels,
            [dict(question_id=q["question_id"], required_leaf_skill_ids=["a"]) for q in questions],
        )
        self.rows = [
            dict(
                problem_id=f"p{i}",
                problem=f"New training question {i}",
                expected_answer="1",
                teacher_solution="Reasoning then \\boxed{1}.",
                final="STALE OLD PROOF",
                primary_skill_id="a",
                clean_verifier={k: True for k in PROOF_FLAGS},
                upstream=dict(
                    K=16,
                    hits=8,
                    source_sha256="source",
                    candidate_binding="binding",
                    demo_ids=["d1", "d2"],
                    demo_pool_identity="pool",
                    demo_seed=1,
                ),
            )
            for i in range(2)
        ]
        atomic_json(self.spec.verified, self.rows)
        model = self.root / "initial"
        atomic_json(model / "config.json", {})
        (model / "model.safetensors").write_bytes(b"fixture")
        self.deployment = dict(
            initial_model=str(model),
            tokenizer_path=str(model),
            environment=dict(
                AVAILABLE_GPUS="0,1,2,3",
                TRAIN_GPUS="0,1,2,3",
                TRAIN_GPU="0",
                TARGET_GPUS="0,1,2,3",
                EDITOR_GPUS="0,1,2,3",
            ),
        )
        self.template = self.root / "template.json"
        atomic_json(
            self.template,
            dict(
                training_method="FULLSFT",
                lora_enabled=False,
                model_identity=checkpoint_fingerprint(model),
                training=dict(weight_decay=0.0, max_grad_norm=1.0),
            ),
        )

    def test_fresh_budget_preserves_current_proof_and_fixes_final_epoch(self):
        receipt = prepare(self.spec, self.deployment, self.template, tokenizer=Tokenizer())
        manifest = read(self.spec.manifest_path)
        self.assertEqual(manifest["training"]["max_steps"], 15)
        self.assertEqual(manifest["training"]["model_checkpoint_steps"], [5, 8, 10, 12, 15])
        self.assertEqual(manifest["training"]["lr_scheduler_type"], "cosine")
        self.assertEqual(manifest["training"]["lr"], 1e-6)
        self.assertEqual(receipt["fixed_final_epoch"], 15)
        self.assertEqual(manifest["samples"][0]["teacher_solution"], self.rows[0]["teacher_solution"])
        self.assertNotIn("final", manifest["samples"][0])
        self.assertFalse(receipt["training_started"])
        with self.assertRaisesRegex(ValueError, "fresh run"):
            prepare(self.spec, self.deployment, self.template, tokenizer=Tokenizer())

    def test_unverified_proof_lost_demo_provenance_and_exact_eval_copy_are_rejected(self):
        cases = []
        bad = deepcopy(self.rows)
        bad[0]["clean_verifier"]["logic_complete"] = False
        cases.append(bad)
        bad = deepcopy(self.rows)
        bad[0]["upstream"]["demo_ids"] = []
        cases.append(bad)
        bad = deepcopy(self.rows)
        bad[0]["problem"] = read(self.spec.questions)[0]["problem"]
        cases.append(bad)
        for changed in cases:
            atomic_json(self.spec.verified, changed)
            with self.assertRaises(ValueError):
                audit_inputs(self.spec)

    def test_wrong_initialization_or_insufficient_training_allocation_are_rejected(self):
        changed = deepcopy(self.deployment)
        changed["environment"].update(TRAIN_GPUS="0,1")
        with self.assertRaisesRegex(ValueError, "four explicit"):
            prepare(self.spec, changed, self.template, tokenizer=Tokenizer())
        template = read(self.template)
        template["model_identity"] = "different"
        atomic_json(self.template, template)
        with self.assertRaisesRegex(ValueError, "Initialization"):
            prepare(self.spec, self.deployment, self.template, tokenizer=Tokenizer())

    def test_unknown_scope_and_posthoc_primary_epoch_are_rejected(self):
        original = read(self.path)
        for changes in [dict(counts={"math500": 1500, "utility": 1500}), dict(primary_epoch=8)]:
            value = deepcopy(original)
            value["evaluation"].update(changes)
            atomic_json(self.path, value)
            with self.assertRaises(ValueError):
                load_spec(self.path, workspace=self.root)

    def test_cpu_cli_imports_without_training_or_service_dependencies(self):
        code = 'import sys; import Aevolve.protocols.weakness.cli; import Aevolve.protocols.weakness.pipeline; assert not {"torch","transformers","httpx","numpy","sympy"} & sys.modules.keys()'
        subprocess.run(
            [sys.executable, "-S", "-c", code],
            cwd="/",
            env=dict(os.environ, PYTHONPATH=str(REPO / "src")),
            check=True,
        )


class CoverageTests(unittest.TestCase):
    def test_actual_rank_logs_detect_missing_steps_frozen_weights_and_wrong_padding(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest = root / "manifest.json"
            output = root / "training"
            atomic_json(
                manifest,
                dict(
                    samples=[dict(problem_id="a"), dict(problem_id="b")],
                    physical_gpus=[0, 1, 2, 3],
                    enhanced_run=dict(
                        training_directory=str(output),
                        plan=dict(
                            rows=2,
                            epochs=2,
                            total_steps=2,
                            global_batch=4,
                            steps_per_epoch=1,
                            sampler_padding_per_epoch=2,
                        ),
                    ),
                ),
            )
            atomic_json(
                output / "result.json",
                dict(
                    samples=2,
                    steps=2,
                    epochs=2,
                    effective_global_batch_size=4,
                    full_training_state_saved=True,
                ),
            )
            audit = dict(
                training_method="FULLSFT",
                lora_enabled=False,
                trainable_fraction=1.0,
                total_parameters=10,
                trainable_parameters=10,
            )
            for rank in range(4):
                atomic_json(output / f"fullsft_parameter_audit_rank_{rank}.json", audit)
                write_jsonl(
                    output / f"data_order_rank_{rank}.jsonl",
                    [dict(step=s, ids=["a" if rank % 2 == 0 else "b"]) for s in range(2)],
                )
            self.assertEqual([r["unique_questions"] for r in audit_coverage(manifest)["epochs"]], [2, 2])
            path = output / "data_order_rank_0.jsonl"
            original = list(jsonl(path))
            write_jsonl(path, original[:1])
            with self.assertRaisesRegex(ValueError, "Missing committed"):
                audit_coverage(manifest)
            write_jsonl(path, original)
            atomic_json(output / "fullsft_parameter_audit_rank_0.json", dict(audit, trainable_fraction=0.5))
            with self.assertRaisesRegex(ValueError, "full-parameter"):
                audit_coverage(manifest)
            atomic_json(output / "fullsft_parameter_audit_rank_0.json", audit)
            for rank in (1, 3):
                write_jsonl(
                    output / f"data_order_rank_{rank}.jsonl", [dict(step=s, ids=["a"]) for s in range(2)]
                )
            with self.assertRaisesRegex(ValueError, "lost questions"):
                audit_coverage(manifest)


if __name__ == "__main__":
    unittest.main()
