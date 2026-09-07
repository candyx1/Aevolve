from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .run_v1_pipeline import _screen_target_baselines, _strict_lineage_pools
from .v1_editor import TargetAnswerVerdict, TargetPrediction
from .v1_editor import OpenAICompatibleTargetModel as RealTargetModel
from .v1_runtime import _consumed_source_ids


class _FakeTarget:
    calls = 0

    def __init__(self, endpoint):
        self.endpoint = endpoint

    def solve(self, problem):
        type(self).calls += 1
        answer = "1" if problem == "easy" else "0"
        return TargetPrediction(problem, answer, "proof", self.endpoint.model)


class _FakeVerifier:
    def __init__(self, endpoint):
        self.endpoint = endpoint

    def judge_target_answer(
        self, *, problem, reference_answer, reference_solution, prediction
    ):
        return TargetAnswerVerdict(
            prediction.answer == reference_answer,
            self.endpoint.model,
            "checked",
        )


class _SometimesFailingTarget(_FakeTarget):
    def solve(self, problem):
        type(self).calls += 1
        if problem == "malformed":
            raise RuntimeError("target response contains no answer")
        return TargetPrediction(problem, "1", "proof", self.endpoint.model)


class BaselineAndProbeTests(unittest.TestCase):
    def test_lineage_pools_never_fall_back_to_unrelated_correct_rows(self):
        targets = {("A", "B"): {"0", "1", "2"}, ("C", "D"): {"3", "4"}}
        assigned = _strict_lineage_pools(
            {"0", "2", "3", "7", "8"}, targets, max_size=50, seed=42
        )

        self.assertEqual(assigned[("A", "B")], ("0", "2"))
        self.assertEqual(assigned[("C", "D")], ("3",))
        self.assertNotIn("7", set().union(*map(set, assigned.values())))

    def test_target_rejects_literal_placeholder_answer(self):
        model = RealTargetModel(
            SimpleNamespace(
                api_base="http://target/v1",
                model="target",
                api_key="dummy",
                timeout=1,
            ),
            transport=lambda *_args: {
                "choices": [{"message": {"content": '{"answer":"final answer","solution":"x"}'}}]
            },
        )
        with self.assertRaisesRegex(Exception, "placeholder answer"):
            model.solve("1+1")

    def test_baseline_screen_keeps_correct_rows_and_reuses_cache(self):
        dataset = [
            {"problem": "easy", "answer": "1", "solution": "proof"},
            {"problem": "hard", "answer": "2", "solution": "proof"},
        ]
        _FakeTarget.calls = 0
        with tempfile.TemporaryDirectory() as directory, patch(
            "Aevolve.run_v1_pipeline.OpenAICompatibleTargetModel", _FakeTarget
        ), patch(
            "Aevolve.run_v1_pipeline.OpenAICompatibleVerifier", _FakeVerifier
        ):
            path = Path(directory) / "screen.json"
            kwargs = dict(
                cache_path=path,
                target_api_base="http://target/v1",
                target_model="target",
                target_api_key="dummy",
                verifier_api_base="http://verifier/v1",
                verifier_model="verifier",
                verifier_api_key="dummy",
                max_workers=2,
            )
            first = _screen_target_baselines(dataset, {"0", "1"}, **kwargs)
            second = _screen_target_baselines(dataset, {"0", "1"}, **kwargs)

        self.assertEqual(first["correct_ids"], ["0"])
        self.assertEqual(second["correct_ids"], ["0"])
        self.assertEqual(_FakeTarget.calls, 2)

    def test_probe_exclusion_contains_only_consumed_sources(self):
        traces = [
            SimpleNamespace(request=SimpleNamespace(source=SimpleNamespace(index_id="2"))),
            SimpleNamespace(request=SimpleNamespace(source=SimpleNamespace(index_id="7"))),
        ]
        self.assertEqual(_consumed_source_ids(traces), {"2", "7"})

    def test_baseline_screen_records_request_failure_as_incorrect(self):
        dataset = [
            {"problem": "easy", "answer": "1", "solution": "proof"},
            {"problem": "malformed", "answer": "2", "solution": "proof"},
        ]
        _SometimesFailingTarget.calls = 0
        with tempfile.TemporaryDirectory() as directory, patch(
            "Aevolve.run_v1_pipeline.OpenAICompatibleTargetModel",
            _SometimesFailingTarget,
        ), patch(
            "Aevolve.run_v1_pipeline.OpenAICompatibleVerifier", _FakeVerifier
        ):
            result = _screen_target_baselines(
                dataset,
                {"0", "1"},
                cache_path=Path(directory) / "screen.json",
                target_api_base="http://target/v1",
                target_model="target",
                target_api_key="dummy",
                verifier_api_base="http://verifier/v1",
                verifier_model="verifier",
                verifier_api_key="dummy",
                max_workers=2,
            )

        self.assertEqual(result["correct_ids"], ["0"])
        self.assertEqual(result["failed_ids"], ["1"])
        self.assertEqual(result["status"], "complete_with_errors")
        self.assertIn("contains no answer", result["rows"][1]["screen_error"])

    def test_baseline_screen_stops_after_each_group_reaches_quota(self):
        dataset = [
            {"problem": "easy", "answer": "1", "solution": "proof"}
            for _ in range(8)
        ]
        _FakeTarget.calls = 0
        with tempfile.TemporaryDirectory() as directory, patch(
            "Aevolve.run_v1_pipeline.OpenAICompatibleTargetModel", _FakeTarget
        ), patch(
            "Aevolve.run_v1_pipeline.OpenAICompatibleVerifier", _FakeVerifier
        ):
            result = _screen_target_baselines(
                dataset,
                set(map(str, range(8))),
                required_groups={"A+B": {"0", "1", "2", "3"},
                                 "C+D": {"4", "5", "6", "7"}},
                required_correct_per_group=2,
                cache_path=Path(directory) / "screen.json",
                target_api_base="http://target/v1",
                target_model="target",
                target_api_key="dummy",
                verifier_api_base="http://verifier/v1",
                verifier_model="verifier",
                verifier_api_key="dummy",
                max_workers=2,
            )

        self.assertEqual(result["status"], "quota_satisfied")
        self.assertEqual(result["screened"], 4)
        self.assertEqual(_FakeTarget.calls, 4)


if __name__ == "__main__":
    unittest.main()
