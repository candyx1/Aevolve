import argparse
import copy
import json
from pathlib import Path
import tempfile
import unittest

import httpx

from .test_v3_gold import _proposal_dict, _raw, _review, _trace
from .v3_gold.consensus import establish_consensus
from .v3_gold.contracts import Proposal
from .v3_gold.utility import select_candidates, load_probe, parse_target, kbu_summary, evaluate
from .v1_gradient_worker import _validate_supervision_lengths
from .v3_gold.probe_reference import checked_brick_reference
from .v3_gold.parallel_kbu import sample_all
from .v3_gold.contracts import stable_hash
import threading


def report_fixture():
    proposal = Proposal.model_validate(_proposal_dict())
    pair = establish_consensus(_raw("A", problem_id=proposal.problem_id),
                               _raw("B", problem_id=proposal.problem_id), "RATIONAL")
    return {"structure_review_protocol": "TWO_SOLUTION_TRAJECTORY_V3_R4", "programs": [{
        "hypothesis": "B_TO_A", "results": [{"slot_id": "reverse0", "pair": pair.model_dump(),
        "review": _review().model_dump(), "proposal": proposal.model_dump(),
        "lineage": {"lineage_id": "COMB_ENUM+PROBABILITY"}}]}]}


def response(content, finish="stop"):
    return {"choices": [{"finish_reason": finish, "message": {"content": content}}]}


class UtilityTests(unittest.TestCase):
    def test_dual_sampler_concurrent_routing_resume_and_gradient_only(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            candidates, _ = select_candidates(report_fixture())
            manifest = {"seed": 42, "kbu_samples": 8, "target_model": "target", "target_max_tokens": 512}
            config = {"ports": [8005, 8006], "concurrency": 1, "model": "/checkpoint", "checkpoint_stat_fingerprint": "checkpoint"}
            calls = []
            barrier = threading.Barrier(2)
            def handler(request):
                if request.url.path.endswith("/gradient"):
                    calls.append("gradient")
                    return httpx.Response(200, json={"gradient_alignment": .2, "gradient_norm": 1,
                        "target_gradient_norm": 1, "worker_fingerprint": "worker"})
                calls.append(request.url.port)
                barrier.wait(timeout=5)  # Both services must receive work concurrently.
                return httpx.Response(200, json=response(r"\boxed{1/2}"))
            with httpx.Client(transport=httpx.MockTransport(handler)) as http:
                trials = sample_all(candidates, manifest, config, output, http)
                self.assertEqual(sample_all(candidates, manifest, config, output, http), trials)
                self.assertEqual(calls.count(8005), 4)
                self.assertEqual(calls.count(8006), 4)
                saved = {"manifest_hash": stable_hash(manifest), "sampling_config": config,
                         "evaluation_status": "KBU_COMPLETE", "trials": trials}
                path = output / "kbu_results.json"
                path.write_text(json.dumps(saved))
                (output / "utility_manifest.json").write_text(json.dumps(manifest))
                args = argparse.Namespace(output=output, kbu_results=path, kbu_samples=8, seed=42,
                    api_base="http://test/v1", q_low=.25, q_high=.75)
                worker = {"fingerprint": "worker", "model": "/checkpoint", "checkpoint_stat_fingerprint": "checkpoint"}
                evaluate(candidates, [], args, worker, http)
                self.assertEqual(len(calls), 9)
                self.assertEqual(calls[-1], "gradient")
                with self.assertRaisesRegex(ValueError, "checkpoint paths"):
                    evaluate(candidates, [], args, {**worker, "model": "/different"}, http)
                saved["manifest_hash"] = "changed"
                path.write_text(json.dumps(saved))
                with self.assertRaisesRegex(ValueError, "input/config mismatch"):
                    evaluate(candidates, [], args, worker, http)

    def test_exact_checked_probe_reference(self):
        question = r"Four numbers, $a_1\,$, $a_2\,$, $a_3\,$, $a_4\,$, are drawn randomly and without replacement from the set $\{1, 2, 3, \dots, 1000\}\,$. Four other numbers, $b_1\,$, $b_2\,$, $b_3\,$, $b_4\,$, are then drawn randomly and without replacement from the remaining set of 996 numbers. Let $p\,$ be the probability that, after a suitable rotation, a brick of dimensions $a_1 \times a_2 \times a_3 \times a_4\,$ can be enclosed in a box of dimensions $b_1 \times b_2 \times b_3 \times b_4\,$, with the sides of the brick parallel to the sides of the box. If $p\,$ is written as a fraction in lowest terms, what is the sum of the numerator and denominator?"
        solution, provenance = checked_brick_reference(question, "6")
        self.assertIn(r"\boxed{6}", solution)
        self.assertEqual(provenance["fitting_patterns"], 14)
        for problem, answer in [(question + "changed", "6"), (question, "7")]:
            with self.assertRaises(ValueError):
                checked_brick_reference(problem, answer)

    def test_unknown_answer_only_probe_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.jsonl"
            path.write_text(json.dumps({"input": "unknown", "answer": "6",
                "solution": "Reference answer only: 6", "metadata": {"reference_solution_kind": "answer_only"}}))
            with self.assertRaisesRegex(ValueError, "unsupported answer-only"):
                load_probe({"probe_sample_ids": ["0"]}, path)

    def test_select_direction_mismatch_without_relabeling_source(self):
        report = report_fixture()
        before = copy.deepcopy(report)
        candidates, _ = select_candidates(report)
        self.assertEqual(len(candidates), 1)
        self.assertFalse(candidates[0]["direction_matched"])
        self.assertEqual(candidates[0]["requested_hypothesis"], "B_TO_A")
        self.assertEqual(candidates[0]["observed_dependency"], "A_TO_B")
        self.assertEqual(report, before)
        self.assertEqual(candidates[0]["gold_response_ids"], ["responseA", "responseB"])

    def test_excludes_probability_only_and_exact_duplicates(self):
        report = report_fixture()
        row = copy.deepcopy(report["programs"][0]["results"][0])
        row["slot_id"] = "duplicate"
        report["programs"][0]["results"].append(row)
        candidates, excluded = select_candidates(report)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(excluded[0]["reason"], "EXACT_DUPLICATE_PROBLEM")
        trace = _trace(skill_a_use="NOT_USED", observed_dependency="NO_CROSS_SKILL_FLOW", dependency_edges=[])
        for row in report["programs"][0]["results"]:
            row["review"] = _review(solution_1=trace, solution_2=trace).model_dump()
        with self.assertRaises(ValueError):
            select_candidates(report)

    def test_canonical_solution_cannot_switch_to_solver_b(self):
        report = report_fixture()
        report["programs"][0]["results"][0]["pair"]["training_solution"] = "Different selected label"
        with self.assertRaisesRegex(ValueError, "canonical"):
            select_candidates(report)

    def test_exact_answer_classes_and_thinking_separation(self):
        left = parse_target(response(r"<think>guess \boxed{9}</think>Answer: \boxed{\frac{2}{4}}"), "RATIONAL")
        right = parse_target(response(r"\boxed{0.5}"), "RATIONAL")
        self.assertEqual(left["answer"], "1/2")
        self.assertEqual(left, right)
        for raw in [response(r"\boxed{1/2}", "length"), response("unfinished"),
                    response(r"<think>\boxed{1/2}"), response(r"\boxed{1/2", "stop")]:
            self.assertEqual(parse_target(raw, "RATIONAL")["status"], "PROTOCOL_FAILED")

    def test_kbu_boundary_and_protocol_failure_separate(self):
        trials = [{"status": "PARSED", "answer": answer} for answer in ["1/2"] * 4 + ["1/3"] * 4]
        result = kbu_summary(trials, "1/2", .25, .75)
        self.assertAlmostEqual(result["kbu"], 1 / 3)
        self.assertEqual(result["category"], "boundary")
        self.assertEqual(result["p_correct_valid_trials"], .5)
        result = kbu_summary(trials + [{"status": "PROTOCOL_FAILED"}], "1/2", .25, .75)
        self.assertEqual(result["category"], "protocol_failed")
        self.assertEqual(result["answer_classes"], {"1/2": 4, "1/3": 4})
        self.assertAlmostEqual(result["correct_yield_all_trials"], 4 / 9)
        stable = kbu_summary(trials[:4], "1/2", .25, .75)
        self.assertEqual(stable["category"], "stable_correct")

    def test_probe_does_not_borrow_test_or_missing_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.jsonl"
            path.write_text(json.dumps({"input": "Question", "solution": "Full reference solution"}) + "\n")
            context = {"probe_sample_ids": ["0"], "test_sample_ids": [], "calibration_sample_ids": []}
            self.assertEqual(load_probe(context, path)[0]["sample_id"], "0")
            context["test_sample_ids"] = ["0"]
            with self.assertRaises(ValueError):
                load_probe(context, path)

    def test_gradient_rejects_truncated_and_empty_supervision(self):
        _validate_supervision_lengths(100, 30, 100)
        with self.assertRaisesRegex(ValueError, "too_long"):
            _validate_supervision_lengths(101, 30, 100)
        with self.assertRaisesRegex(ValueError, "empty"):
            _validate_supervision_lengths(30, 30, 100)

    def test_fixed_kbu_gradient_calls_and_resume_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            candidates, _ = select_candidates(report_fixture())
            calls = []

            def handler(request):
                body = json.loads(request.content)
                calls.append(request.url.path)
                if request.url.path.endswith("/gradient"):
                    self.assertEqual(len(body["samples"]), 1)
                    self.assertEqual(body["samples"][0]["output"], candidates[0]["training_output"])
                    return httpx.Response(200, json={"gradient_alignment": .25, "gradient_norm": 1,
                        "target_gradient_norm": 1, "worker_fingerprint": "worker"})
                self.assertNotIn("gold_answer", body)
                return httpx.Response(200, json=response(r"\boxed{1/2}"))

            args = argparse.Namespace(output=Path(directory), kbu_samples=8, seed=42,
                api_base="http://test/v1", target_model="target", target_max_tokens=512, q_low=.25, q_high=.75)
            probe = [{"input": "probe question", "output": "probe solution"}]
            with httpx.Client(transport=httpx.MockTransport(handler)) as http:
                first = evaluate(candidates, probe, args, {"fingerprint": "worker"}, http)
                second = evaluate(candidates, probe, args, {"fingerprint": "worker"}, http)
            self.assertEqual(len(calls), 9)
            self.assertEqual(calls.count("/v1/gradient"), 1)
            self.assertEqual(first, second)
            self.assertEqual(first[0]["kbu_result"]["category"], "stable_correct")
            self.assertFalse(first[0]["boundary_eligible"])


if __name__ == "__main__":
    unittest.main()
