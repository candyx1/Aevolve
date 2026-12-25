from __future__ import annotations

import tempfile
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from .anchors.core import (
    build_anchor_record,
    build_joint_bundles,
    extract_final_answer,
    extract_last_boxed,
    parse_level,
    problem_hash,
    summarize_trials,
    write_jsonl,
)
from .anchors.schema import (
    AnchorBundle,
    AnswerType,
    BehaviorSummary,
    MasteryTier,
    SkillAnnotation,
    SkillEvidence,
    SourceProblem,
    TargetTrial,
    TrialStatus,
)
from .regenerate_seeds import compile_joint_seeds


def _source(problem_id: str, level: int = 3) -> SourceProblem:
    problem = f"Compute the value in atomic problem {problem_id}."
    return SourceProblem(
        problem_id=problem_id,
        source_dataset="MATH",
        source_split="train",
        problem=problem,
        solution=r"Thus the answer is \boxed{1}.",
        gold_answer="1",
        answer_type=AnswerType.INTEGER,
        math_type="Algebra",
        level=level,
        contains_asymptote=False,
        is_multi_part=False,
        normalized_problem_hash=problem_hash(problem),
        source_hash=problem_hash(problem_id),
    )


def _summary(problem_id: str) -> BehaviorSummary:
    return BehaviorSummary(
        problem_id=problem_id,
        protocol_fingerprint="fp",
        num_trials=4,
        num_correct=4,
        num_incorrect=0,
        num_unresolved=0,
        num_protocol_failed=0,
        fixed_budget_correct_rate=1.0,
        all_parse_success=True,
        all_resolved=True,
        mastery_tier=MasteryTier.PRIMARY,
        anchor_eligible=True,
    )


def _annotation(problem_id: str, positive: str, forbidden: str) -> SkillAnnotation:
    skills = (
        "ALG_MANIPULATION",
        "ALG_SEQUENCES",
        "R_OPTIMIZE",
        "COMB_ENUM",
        "PROBABILITY",
        "R_CASES",
    )
    evidence = tuple(
        SkillEvidence(
            skill_id=skill,
            necessary=skill == positive,
            confidence=0.95
            if skill == positive
            else (0.05 if skill == forbidden else 0.1),
            evidence_from_problem="evidence",
            evidence_from_solution="evidence",
        )
        for skill in skills
    )
    return SkillAnnotation(
        problem_id=problem_id,
        taxonomy_version="math_skills_v1",
        required_skills=evidence,
        supporting_skills=(),
        dependency_edges=(),
        reasoning_depth_bin="MEDIUM",
        annotation_status="VERIFIED",
        raw_tagger_output="{}",
    )


class AnchorPoolTests(unittest.TestCase):
    def test_math_verify_is_thread_safe(self) -> None:
        from .anchors.cli import _verify_equivalent

        calls = []

        def fake_parse(value, *, parsing_timeout="unset"):
            calls.append(parsing_timeout)
            return [value]

        module = types.SimpleNamespace(parse=fake_parse, verify=lambda left, right: True)
        with patch.dict("sys.modules", {"math_verify": module}):
            with ThreadPoolExecutor(max_workers=1) as executor:
                status, reason = executor.submit(_verify_equivalent, "1", "1").result()
        self.assertEqual(status, TrialStatus.CORRECT)
        self.assertIsNone(reason)
        self.assertEqual(calls, [None, None])

    def test_level_and_nested_boxed(self) -> None:
        self.assertEqual(parse_level("Level 4"), 4)
        self.assertEqual(
            extract_last_boxed(r"x=\boxed{\frac{1+\sqrt{5}}{2}}"),
            r"\frac{1+\sqrt{5}}{2}",
        )
        self.assertEqual(
            extract_final_answer(r"work \boxed{3}\nFINAL_ANSWER: \boxed{7}")[0], "7"
        )

    def test_protocol_failure_disqualifies_anchor(self) -> None:
        trials = [
            TargetTrial(
                problem_id="p",
                protocol_fingerprint="fp",
                trial_index=i,
                seed=i,
                raw_response="",
                extracted_answer="1",
                extraction_method="x",
                status=(TrialStatus.PROTOCOL_FAILED if i == 3 else TrialStatus.CORRECT),
                judge_method="MATH_VERIFY",
                judge_reason=None,
                latency_seconds=0.0,
            )
            for i in range(4)
        ]
        summary = summarize_trials("p", "fp", trials)
        self.assertFalse(summary.anchor_eligible)
        self.assertEqual(summary.mastery_tier, MasteryTier.INELIGIBLE)

    def test_primary_secondary_and_atomic_only(self) -> None:
        trials = [
            TargetTrial(
                problem_id="p",
                protocol_fingerprint="fp",
                trial_index=i,
                seed=i,
                raw_response="",
                extracted_answer="1",
                extraction_method="x",
                status=(TrialStatus.INCORRECT if i == 3 else TrialStatus.CORRECT),
                judge_method="MATH_VERIFY",
                judge_reason=None,
                latency_seconds=0.0,
            )
            for i in range(4)
        ]
        self.assertEqual(
            summarize_trials("p", "fp", trials).mastery_tier, MasteryTier.SECONDARY
        )
        row = build_anchor_record(
            _source("p"),
            _summary("p"),
            _annotation("p", "COMB_ENUM", "PROBABILITY"),
            "COMB_ENUM",
            {"PROBABILITY"},
        )
        self.assertIsNotNone(row)
        rejected = build_anchor_record(
            _source("p"),
            _summary("p"),
            _annotation("p", "PROBABILITY", "COMB_ENUM"),
            "COMB_ENUM",
            {"PROBABILITY"},
        )
        self.assertIsNone(rejected)

    def test_same_seed_same_frozen_bundles(self) -> None:
        def pool(prefix: str, positive: str, forbidden: str):
            output = []
            for i in range(8):
                row = build_anchor_record(
                    _source(f"{prefix}{i}"),
                    _summary(f"{prefix}{i}"),
                    _annotation(f"{prefix}{i}", positive, forbidden),
                    positive,
                    {forbidden},
                )
                output.append(row.model_copy(update={"embedding_cluster": i % 4}))
            return output

        a = pool("a", "COMB_ENUM", "PROBABILITY")
        b = pool("b", "PROBABILITY", "COMB_ENUM")
        first = build_joint_bundles(
            "COMB_ENUM__PROBABILITY", a, b, count=4, seed=1000, pool_fingerprint="p"
        )
        second = build_joint_bundles(
            "COMB_ENUM__PROBABILITY", a, b, count=4, seed=1000, pool_fingerprint="p"
        )
        self.assertEqual(first, second)
        self.assertTrue(all(len(row.all_anchor_ids) == 4 for row in first))

    def test_runtime_compiles_full_frozen_bundle_context(self) -> None:
        from .regenerate_runtime import (
            RegenerateRuntimeConfig,
            RegenerateRuntimeEvaluator,
        )
        from .regenerate_schema import LineageContext

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = []
            for index, (positive, forbidden) in enumerate(
                (
                    ("COMB_ENUM", "PROBABILITY"),
                    ("COMB_ENUM", "PROBABILITY"),
                    ("PROBABILITY", "COMB_ENUM"),
                    ("PROBABILITY", "COMB_ENUM"),
                )
            ):
                item = build_anchor_record(
                    _source(f"p{index}"),
                    _summary(f"p{index}"),
                    _annotation(f"p{index}", positive, forbidden),
                    positive,
                    {forbidden},
                )
                records.append(item.model_copy(update={"embedding_cluster": index}))
            records_path = root / "records.jsonl"
            write_jsonl(records_path, records)
            bundle = AnchorBundle(
                bundle_id="bundle",
                lineage_id="COMB_ENUM__PROBABILITY",
                lineage_kind="JOINT",
                skill_a="COMB_ENUM",
                skill_b="PROBABILITY",
                skill_a_anchor_ids=("p0", "p1"),
                skill_b_anchor_ids=("p2", "p3"),
                all_anchor_ids=("p0", "p1", "p2", "p3"),
                selection_seed=1,
                selector_version="v1",
                pool_fingerprint="pool",
            )
            bundle_path = root / "bundles.jsonl"
            write_jsonl(bundle_path, [bundle])
            dataset = root / "dataset.jsonl"
            dataset.write_text(
                '{"input":"probe","answer":"1","metadata":{"reference_solution":"FINAL_ANSWER: 1"}}\n'
                '{"input":"test","answer":"1","metadata":{"reference_solution":"FINAL_ANSWER: 1"}}\n',
                encoding="utf-8",
            )
            context = LineageContext(
                run_class="EXPLORATORY_REGENERATE_V1",
                lineage_id="COMB_ENUM+PROBABILITY",
                weakness_ids=("COMB_ENUM", "PROBABILITY"),
                logic="AND",
                dependency_hypothesis="serial_or_joint",
                weakness_description="count then probability",
                dataset_path=str(dataset),
                anchor_dataset_path=str(records_path),
                anchor_bundle_manifest=str(bundle_path),
                evaluation_bundle_ids=("bundle",),
                anchor_sample_ids=("p0", "p1", "p2", "p3"),
                probe_sample_ids=("0",),
                calibration_sample_ids=(),
                test_sample_ids=("1",),
                control_sample_ids=(),
                target_hash="target",
                source_manifest_hash="source",
            )
            runtime = RegenerateRuntimeEvaluator(
                context=context,
                generation=None,
                independent_solver=None,
                target=None,
                verifier=None,
                gradient_client=None,
                config=RegenerateRuntimeConfig(),
            )
            requests = runtime._compile_requests(compile_joint_seeds(attempts=8)[0])
            self.assertEqual(len(requests), 8)
            self.assertIn("[A1]", requests[0].prompt)
            self.assertIn("[B2]", requests[0].prompt)
            self.assertEqual(requests[0].source.metadata["anchor_bundle_id"], "bundle")


if __name__ == "__main__":
    unittest.main()
