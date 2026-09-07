from __future__ import annotations

import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

from pydantic import ValidationError

from .regenerate_genome import parse_regenerate_genome, serialize_regenerate_genome
from .regenerate_patch import materialize_v1_typed_candidate
from .regenerate_schema import GeneratorProgram, LineageContext, validate_program_mutation
from .regenerate_seeds import compile_joint_seeds
from .run_regenerate_v1_pipeline import _load_evaltree_outcomes, _split_joint_samples
from .v1_contracts import (
    extract_final_answer,
    require_json_bool,
    validate_single_answer,
)
from .v1_editor import (
    EditorEndpoint,
    OpenAICompatibleTargetModel,
    OpenAICompatibleVerifier,
    _canonicalize_editor_answer,
    _extract_json,
    _message_text,
    _repair_solution_submission,
)
from .v1_gradient_worker import _bounded_generation_budget
from .v1_schema import WeaknessEditProgram
from .v1_surrogate import semantic_entropy


def _load_program(row):
    return GeneratorProgram.model_validate_json(json.dumps(row), strict=True)


class RegenerateV1Tests(unittest.TestCase):
    def test_json_false_is_not_truthy(self) -> None:
        self.assertIs(require_json_bool(False, "legal"), False)
        with self.assertRaisesRegex(ValueError, "JSON boolean"):
            require_json_bool("false", "legal")

    def test_final_answer_extractor_uses_last_submission(self) -> None:
        raw = "candidate 7\nFINAL_ANSWER: 8\ncheck again\nFINAL_ANSWER: 9"
        self.assertEqual(extract_final_answer(raw), "9")
        self.assertEqual(extract_final_answer(r"work then \boxed{3}"), "3")
        self.assertEqual(
            extract_final_answer("The probability is 4/9. FINAL_ANSWER: 4/9"),
            "4/9",
        )
        self.assertEqual(extract_final_answer(r"done.\nFINAL_ANSWER: 2"), "2")
        self.assertIsNone(extract_final_answer("reasoning only"))

    def test_deterministic_answer_protocol_repairs(self) -> None:
        repaired, repairs = _repair_solution_submission(
            "After simplification, the value is 77.", "77"
        )
        self.assertEqual(repaired.splitlines()[-1], "FINAL_ANSWER: 77")
        self.assertEqual(repairs, ("appended_final_answer_marker",))
        unchanged, repairs = _repair_solution_submission("unfinished derivation", "77")
        self.assertEqual(unchanged, "unfinished derivation")
        self.assertEqual(repairs, ())
        self.assertEqual(
            _canonicalize_editor_answer(r"\boxed{7/9}", "RATIONAL")[0],
            "7/9",
        )
        self.assertEqual(
            _canonicalize_editor_answer("a_n = 3^n-2^n", "EXACT_REAL_EXPRESSION")[0],
            "3^n-2^n",
        )

    def test_single_answer_contract_rejects_prose_and_multiple_results(self) -> None:
        self.assertEqual(validate_single_answer("7/36", "RATIONAL"), "7/36")
        self.assertEqual(validate_single_answer(r"\sqrt{2}+1", "EXACT_REAL_EXPRESSION"), r"\sqrt{2}+1")
        with self.assertRaisesRegex(ValueError, "multiple clauses"):
            validate_single_answer("3 and 5", "EXACT_REAL_EXPRESSION")
        with self.assertRaisesRegex(ValueError, "not prose"):
            validate_single_answer("The answer is 7", "INTEGER")

    def test_semantic_entropy_accepts_equivalence_classes(self) -> None:
        answers = ("x is 3", "the value of x is 3", "4")
        lexical = semantic_entropy(answers)
        semantic = semantic_entropy(answers, classes=(0, 0, 1))
        self.assertGreater(lexical, semantic)
        self.assertEqual(semantic_entropy(answers[:2], classes=(0, 0)), 0.0)

    def test_generator_program_is_strict_and_forbids_extra_fields(self) -> None:
        row = compile_joint_seeds()[0].model_dump(mode="json")
        row["target"] = {"weakness_ids": ["A", "B"]}
        with self.assertRaises(ValidationError):
            _load_program(row)

    def test_eight_attempt_pilot_budget_is_schema_valid(self) -> None:
        program = compile_joint_seeds(attempts=8)[0]
        self.assertEqual(program.output.attempted_candidates, 8)

    def test_final_answer_solver_uses_retryable_json_contract(self) -> None:
        requests = []

        def transport(url, headers, body, timeout):
            requests.append(body)
            return {
                "choices": [
                    {"message": {"content": '{"answer":"2/3","solution":"count"}'}}
                ]
            }

        target = OpenAICompatibleTargetModel(
            EditorEndpoint("http://local/v1", "qwen", "dummy"), transport=transport
        )
        prediction = target.solve_final_answer("one plus one")
        self.assertEqual(prediction.answer, "2/3")
        self.assertEqual(prediction.solution, "count\nFINAL_ANSWER: 2/3")
        self.assertEqual(target.request_count, 1)
        self.assertEqual(requests[0]["response_format"], {"type": "json_object"})
        self.assertEqual(
            requests[0]["chat_template_kwargs"], {"enable_thinking": True}
        )
        self.assertEqual(requests[0]["max_tokens"], 6144)

    def test_deepseek_reasoning_content_is_parsed_and_preserved(self) -> None:
        message = {
            "role": "assistant",
            "content": "",
            "reasoning_content": (
                'checking the candidate\n{"legal":true,"gold_correct":true,'
                '"target_weakness_present":true,"reason":"ok"}'
            ),
        }
        raw = _message_text({"choices": [{"message": message}]})
        self.assertIn("checking the candidate", raw)
        parsed = _extract_json(raw, required_keys=("legal", "gold_correct"))
        self.assertIs(parsed["legal"], True)
        self.assertIs(parsed["gold_correct"], True)

    def test_json_extractor_prefers_expected_outer_schema(self) -> None:
        raw = json.dumps(
            {
                "problem": "p",
                "answer": "1",
                "solution": "FINAL_ANSWER: 1",
                "answer_type": "INTEGER",
                "target_weakness_present": True,
                "applied_operators": ["REGENERATE"],
                "solution_steps": [{"step": "nested object must not win"}],
            }
        )
        parsed = _extract_json(
            raw,
            required_keys=(
                "problem",
                "answer",
                "solution",
                "answer_type",
                "target_weakness_present",
                "applied_operators",
            ),
        )
        self.assertEqual(parsed["problem"], "p")
        self.assertIs(parsed["target_weakness_present"], True)

    def test_verifier_retains_thinking_budget_of_16384(self) -> None:
        requests = []

        def transport(url, headers, body, timeout):
            requests.append(body)
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"correct":true,"reason":"equivalent"}',
                            "reasoning_content": "checked carefully",
                        }
                    }
                ]
            }

        verifier = OpenAICompatibleVerifier(
            EditorEndpoint("https://api.deepseek.com/v1", "deepseek-v4-flash", "x"),
            transport=transport,
        )
        verdict = verifier.judge_answer_equivalence(
            problem="1+1", left_answer="2", right_answer="2"
        )
        self.assertTrue(verdict.correct)
        self.assertEqual(requests[0]["max_tokens"], 16384)
        self.assertNotIn("chat_template_kwargs", requests[0])

    def test_target_generation_budget_respects_total_context(self) -> None:
        self.assertEqual(_bounded_generation_budget(6144, 1000, 8192), 6144)
        self.assertEqual(_bounded_generation_budget(6144, 3000, 8192), 5192)
        with self.assertRaisesRegex(ValueError, "leaving no room"):
            _bounded_generation_budget(6144, 8192, 8192)

    def test_evaltree_outcomes_are_loaded_without_target_resampling(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            path.write_text("[1, 0, true, false]", encoding="utf-8")
            self.assertEqual(
                _load_evaltree_outcomes(path), (True, False, True, False)
            )

    def test_sparse_correct_joint_split_uses_available_strict_members(self) -> None:
        outcomes = tuple(index == 3 for index in range(32))
        split = _split_joint_samples(
            positive=tuple(map(str, range(15))),
            control=tuple(map(str, range(15, 32))),
            outcomes=outcomes,
            seed=42,
        )
        self.assertEqual(split["anchor_correct"], ("3",))
        self.assertEqual(len(split["anchor_incorrect"]), 3)
        self.assertEqual(set(split["anchor"]) & set(map(str, range(15, 32))), set())

        seeds = compile_joint_seeds(
            attempts=8,
            correct_count=len(split["anchor_correct"]),
            incorrect_count=len(split["anchor_incorrect"]),
        )
        self.assertTrue(all(seed.anchor.correct_count == 1 for seed in seeds))
        self.assertTrue(all(seed.anchor.incorrect_count == 3 for seed in seeds))

    def test_mutation_guard_allows_exactly_one_major_block(self) -> None:
        parent = compile_joint_seeds()[0]
        row = parent.model_dump(mode="json")
        row["representation"] = {"mode": "mixed"}
        child = _load_program(row)
        self.assertEqual(validate_program_mutation(parent, child), "representation")

        two = child.model_dump(mode="json")
        two["novelty"] = {"band": "high", "require_new_structure": True}
        with self.assertRaisesRegex(ValueError, "exactly one"):
            validate_program_mutation(parent, _load_program(two))

    def test_trusted_patch_cannot_change_output_budget(self) -> None:
        parent = compile_joint_seeds()[0]
        code = serialize_regenerate_genome(parent)
        patch = {
            "block": "representation",
            "old_value": {"mode": "symbolic"},
            "new_value": {"mode": "mixed"},
            "reason": "explore representation",
        }
        child = parse_regenerate_genome(
            materialize_v1_typed_candidate(code, json.dumps(patch), "child")
        )
        self.assertEqual(child.program.representation.mode.value, "mixed")
        self.assertEqual(child.program.output, parent.output)

    def test_full_program_optimizer_response_is_recovered_as_one_block_patch(self) -> None:
        parent = compile_joint_seeds()[0]
        row = parent.model_dump(mode="json")
        row["representation"] = {"mode": "mixed"}
        response = json.dumps(row)
        child = parse_regenerate_genome(
            materialize_v1_typed_candidate(
                serialize_regenerate_genome(parent), response, "child"
            )
        )
        self.assertEqual(child.program.representation.mode.value, "mixed")
        self.assertEqual(validate_program_mutation(parent, child.program), "representation")

    def test_partial_optimizer_patch_recovers_old_value_from_parent(self) -> None:
        parent = compile_joint_seeds()[0]
        response = json.dumps(
            {
                "target_block": "representation",
                "new_value": {"mode": "mixed"},
                "reason": "explore mixed representation",
            }
        )
        child = parse_regenerate_genome(
            materialize_v1_typed_candidate(
                serialize_regenerate_genome(parent), response, "child"
            )
        )
        self.assertEqual(child.program.representation.mode.value, "mixed")
        self.assertEqual(validate_program_mutation(parent, child.program), "representation")

    def test_regenerate_dispatch_passes_parent_to_full_program_recovery(self) -> None:
        from .v1_patch import materialize_v1_typed_candidate as dispatched_materialize

        parent = compile_joint_seeds()[0]
        row = parent.model_dump(mode="json")
        row["representation"] = {"mode": "mixed"}
        with patch.dict("os.environ", {"AEVOLVE_PROGRAM_SCHEMA": "REGENERATE_ONLY_V1"}):
            child = parse_regenerate_genome(
                dispatched_materialize(
                    serialize_regenerate_genome(parent), json.dumps(row), "child"
                )
            )
        self.assertEqual(validate_program_mutation(parent, child.program), "representation")

    def test_legacy_schema_rejects_string_boolean(self) -> None:
        from .regenerate_runtime import _legacy_program

        context = LineageContext(
            run_class="EXPLORATORY_REGENERATE_V1",
            lineage_id="A+B",
            weakness_ids=("A", "B"),
            logic="AND",
            dependency_hypothesis="joint",
            weakness_description="A and B",
            dataset_path="dataset.jsonl",
            anchor_sample_ids=("0",),
            probe_sample_ids=("1",),
            calibration_sample_ids=("2",),
            test_sample_ids=("3",),
            control_sample_ids=(),
            target_hash="t",
            source_manifest_hash="m",
        )
        row = _legacy_program(compile_joint_seeds()[0], context).to_dict()
        row["VALIDATE"]["target_presence"] = "false"
        with self.assertRaisesRegex(ValueError, "JSON boolean"):
            WeaknessEditProgram.from_dict(row)

    def test_invalid_attempts_remain_in_scoring_denominator(self) -> None:
        from .regenerate_runtime import RegenerateRuntimeConfig, RegenerateRuntimeEvaluator

        runtime = object.__new__(RegenerateRuntimeEvaluator)
        runtime.config = RegenerateRuntimeConfig(min_boundary_count=1)
        runtime.context = SimpleNamespace()
        traces = tuple(
            SimpleNamespace(
                passed=False,
                request=SimpleNamespace(request_id=f"r{index}"),
                edited=None,
            )
            for index in range(16)
        )
        metrics = runtime._score(
            compile_joint_seeds()[0], traces, (), (), {}
        )
        self.assertEqual(metrics["attempted_count"], 16.0)
        self.assertEqual(metrics["scoring_denominator"], 16.0)
        self.assertEqual(metrics["combined_score"], -1.0)

    def test_pre_gate_score_rewards_valid_and_gold_verified_progress(self) -> None:
        from .regenerate_runtime import RegenerateRuntimeConfig, RegenerateRuntimeEvaluator

        runtime = object.__new__(RegenerateRuntimeEvaluator)
        runtime.config = RegenerateRuntimeConfig(min_boundary_count=2)
        runtime.context = SimpleNamespace(anchor_sample_ids=())
        trace = SimpleNamespace(
            passed=True,
            request=SimpleNamespace(request_id="r0"),
            edited=SimpleNamespace(problem="A new problem"),
        )
        metrics = runtime._score(
            compile_joint_seeds()[0], (trace,), (trace,), (), {}
        )
        self.assertGreater(metrics["combined_score"], -1.0)
        self.assertLess(metrics["combined_score"], 0.0)
        self.assertAlmostEqual(metrics["gate_progress"], 0.6)
        self.assertEqual(metrics["boundary_gate_passed"], 0.0)

    def test_generation_protocol_failures_are_reported(self) -> None:
        from .regenerate_runtime import RegenerateRuntimeConfig, RegenerateRuntimeEvaluator

        runtime = object.__new__(RegenerateRuntimeEvaluator)
        runtime.config = RegenerateRuntimeConfig(min_boundary_count=1)
        runtime.context = SimpleNamespace(anchor_sample_ids=())
        trace = SimpleNamespace(
            passed=False,
            request=SimpleNamespace(request_id="r0"),
            edited=None,
            attempts=(
                SimpleNamespace(
                    error=(
                        "EditorResponseError:verify response parse failed: "
                        "ValueError:editor response contains no JSON object"
                    )
                ),
            ),
        )
        metrics = runtime._score(
            compile_joint_seeds()[0], (trace,), (), (), {}
        )
        self.assertEqual(metrics["generation_attempt_count"], 1.0)
        self.assertEqual(metrics["verifier_protocol_failure_count"], 1.0)
        self.assertEqual(metrics["protocol_failure_count"], 1.0)
        self.assertEqual(metrics["protocol_failure_rate"], 1.0)

    def test_regenerate_default_uses_eight_kbu_trials(self) -> None:
        from .regenerate_runtime import RegenerateRuntimeConfig

        self.assertEqual(RegenerateRuntimeConfig().kbu_samples, 8)

    def test_deterministic_math_negative_is_preserved(self) -> None:
        from .v1_math_verifier import MathAnswerVerifier

        verifier = MathAnswerVerifier(
            parse_function=lambda value, **_: [str(value).strip()],
            verify_function=lambda left, right: left == right,
        )
        result = verifier.check(
            source_answer="1",
            edited_answer="2",
            edited_solution="FINAL_ANSWER: 2",
            regenerate=False,
        )
        self.assertIs(result.equivalent, False)
        self.assertIs(result.hard_passed, False)


if __name__ == "__main__":
    unittest.main()
