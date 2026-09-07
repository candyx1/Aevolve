import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent / "openevolve"))

from .v3_gold.difficulty_calibration import DifficultyCalibrator, classify_difficulty, calibration_fingerprint
from .v3_gold.difficulty_trace import (difficulty_trace, completion_and_kbu, aggregate_difficulty,
    CandidateUtilityTrace, attach_difficulty_artifact, feedback)
from .v3_gold.r5_smoke import select_calibration
import argparse
import httpx
import asyncio


def response(answer="1", finish="stop"):
    return {"choices": [{"finish_reason": finish, "message": {"content": r"<think>check</think>\boxed{"+answer+"}"}}],
            "usage": {"completion_tokens": 20}}


class R5Tests(unittest.TestCase):
    def test_resume_legacy_teacher_results_without_api_key(self):
        from .v3_gold.r5_smoke import migrate_legacy_labels, prepare_labels, label_key
        from .v3_gold.contracts import SolverConfig, stable_hash
        from .v3_gold.difficulty_calibration import TEACHER_PROTOCOL
        cfg = SolverConfig()
        selected = [{"problem_id": str(i), "problem": f"question {i}"} for i in range(2)]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); labels=root/"calibration_labels"; labels.mkdir()
            for i,row in enumerate(selected):
                result={"input":row["problem"],"teacher_protocol":TEACHER_PROTOCOL,
                        "status":"REFERENCE_MATCH" if i==0 else "TEACHER_REJECT", "output":"proof"}
                (labels/f"{stable_hash(row)}.json").write_text(json.dumps(result))
            old={"teacher_config":cfg.model_dump(),"teacher_protocol":TEACHER_PROTOCOL,"source_hashes":{"old":"code"}}
            migrate_legacy_labels(root,selected,cfg,old)
            with patch("Aevolve.v3_gold.r5_smoke.DeepSeekClient", side_effect=AssertionError("must not initialize API client")):
                reused=asyncio.run(prepare_labels(selected,cfg,root,10))
            self.assertEqual(len(reused),1)
            self.assertTrue((labels/f"{label_key(selected[1],cfg)}.json").exists())
            changed=cfg.model_copy(update={"max_tokens":32768})
            migrate_legacy_labels(root,selected,changed,old)
            self.assertFalse((labels/f"{label_key(selected[0],changed)}.json").exists())

    def test_smoke_measure_with_mock_worker_and_cache(self):
        from .v3_gold.r5_smoke import measure
        from .regenerate_seeds import compile_v3_reliability_seeds
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seeds = root / "seeds"; seeds.mkdir()
            for name, seed in zip(["A_TO_B","B_TO_A","JOINT"], compile_v3_reliability_seeds()):
                (seeds / f"{name}.json").write_text(seed.model_dump_json())
            keys = ["checkpoint_stat_fingerprint", "template_hash", "max_length", "lora_rank", "lora_alpha", "lora_dropout", "target_modules", "seed", "loss", "gradient_mode", "parameter_dtype"]
            worker = {k: "same" for k in keys}
            worker.update(strict_gradient=True, difficulty_metric_version="R5", fingerprint="worker")
            candidate = {"sample_id": "c", "problem": "question", "training_output": "proof", "answer_type": "INTEGER", "gold_answer": "1", "gradient": {"gradient_alignment": .3}, "slot_id": "slot", "requested_hypothesis": "A_TO_B", "observed_dependency": "A_TO_B"}
            labels = [{"source_id": str(i), "input": f"cal {i}", "output": "proof"} for i in range(64)]
            args = argparse.Namespace(parent=root, output=root, seeds=seeds, seconds=60, api_base="http://test/v1", nll_cache=None)
            calls = []
            def handler(request):
                if request.method == "GET": return httpx.Response(200, json=worker)
                calls.append(1)
                return httpx.Response(200, json={"worker_fingerprint": "worker", "results": [{"raw_gold_mean_nll": .2, "supervised_token_count": 2, "sequence_too_long": False, "unresolved_reason": None}]})
            real_client = httpx.Client
            for _ in range(2):
                client = real_client(transport=httpx.MockTransport(handler))
                with patch("Aevolve.v3_gold.r5_smoke.httpx.Client", return_value=client), patch("Aevolve.v3_gold.r5_smoke.raw_rollouts", return_value={"c":[response()]*8}):
                    measure(args, {"results":[candidate],"worker":worker}, labels, {"calibration_count":64})
            self.assertEqual(len(calls), 65)
            result = json.loads((root/"r5_result.json").read_text())
            self.assertEqual(result["evaluation_status"], "COMPLETE")
            self.assertEqual(result["candidate_traces"][0]["difficulty"]["percentile"], 1.)
            self.assertTrue(list((root/"openevolve_artifacts").glob("*.json")))

    def test_percentile_monotonic_ties_and_nonfinite(self):
        cal = DifficultyCalibrator.from_values([0.]*32+[1.]*32, "fp")
        self.assertEqual([cal.percentile(v) for v in [0., .5, 1., 2.]], [.5, .5, 1., 1.])
        for value in [float("nan"), float("inf"), -1.]:
            with self.assertRaises(ValueError): cal.percentile(value)
        with self.assertRaises(ValueError): DifficultyCalibrator.from_values([1.]*25, "fp")

    def test_broad_band_boundaries(self):
        for value in [.15,.5,.9]: self.assertEqual(classify_difficulty(value), "BROAD_TARGET")
        self.assertEqual(classify_difficulty(.05), "EASY")
        self.assertEqual(classify_difficulty(.97), "HARD")

    def test_six_correct_two_truncated(self):
        completion, behavior = completion_and_kbu([response()]*6+[response("99","length")]*2,"INTEGER","1")
        self.assertEqual(completion.completion_rate, .75)
        self.assertEqual(behavior["kbu"], 0.)
        self.assertEqual(behavior["gold_rate_given_complete"], 1.)
        self.assertEqual(behavior["category"], "STABLE_CORRECT_WITH_COMPLETION_RISK")

    def test_zero_complete_and_unparseable_stop(self):
        completion, behavior = completion_and_kbu([response("99","length")]*8,"INTEGER","1")
        self.assertIsNone(behavior["kbu"])
        self.assertEqual(behavior["category"], "COMPLETION_UNRESOLVED")
        bad = response(); bad["choices"][0]["message"]["content"] = "no answer"
        completion, behavior = completion_and_kbu([response()]*5+[bad]*3,"INTEGER","1")
        self.assertEqual(completion.completion_rate, 1.)
        self.assertIsNone(behavior["kbu"])
        self.assertEqual(behavior["valid_answer_trials"], 5)

    def test_too_long_unresolved_and_insufficient_calibration(self):
        raw = {"raw_gold_mean_nll": None, "supervised_token_count": 0, "sequence_too_long": True,
               "unresolved_reason": "SUPERVISED_SEQUENCE_TOO_LONG"}
        self.assertEqual(difficulty_trace(raw, None).region, "UNRESOLVED")
        result = difficulty_trace({"raw_gold_mean_nll": .2, "supervised_token_count": 10}, None)
        self.assertEqual(result.raw_gold_mean_nll, .2)
        self.assertIsNone(result.percentile)

    def test_fingerprint_changes_with_pool_and_worker(self):
        a = calibration_fingerprint({"mask": 1}, [{"output": "a"}])
        self.assertNotEqual(a, calibration_fingerprint({"mask": 2}, [{"output": "a"}]))
        self.assertNotEqual(a, calibration_fingerprint({"mask": 1}, [{"output": "b"}]))

    def test_trace_only_score_bit_identical(self):
        from openevolve.evaluation_result import EvaluationResult
        for score in [-0., .35625, -.1]:
            old = {"combined_score": score, "mean_kbu": .3}
            result = attach_difficulty_artifact(old, {"feedback_code": "DISTRIBUTION_TOO_EASY"})
            self.assertIsInstance(result, EvaluationResult)
            self.assertEqual(struct.pack("!d", result.metrics["combined_score"]), struct.pack("!d", score))
            self.assertEqual(result.metrics, old)
            self.assertIn("difficulty_trace", result.artifacts)

    def test_train_only_deduplicated_selection(self):
        rows = [{"problem": str(i), "source_split": "train", "level": 3, "solution": "proof", "gold_answer": "1", "answer_type": "INTEGER"} for i in range(8)]
        rows.append({**rows[0], "source_split": "test", "problem": "test"})
        selected = select_calibration(rows + rows, {"0"}, 7, 42)
        self.assertEqual(len({r["problem"] for r in selected}), 7)
        self.assertNotIn("0", [r["problem"] for r in selected])

    def test_aggregate_completion_prioritized_and_no_easy_reward(self):
        self.assertEqual(feedback(.1,.9,.1,0.,.2)[0], "COMPLETION_UNSTABLE")
        self.assertEqual(feedback(.5,.1,.8,.1,1.)[0], "DIFFICULTY_WELL_PLACED")
        self.assertEqual(aggregate_difficulty([])["feedback_code"], "DIFFICULTY_UNRESOLVED")

    def test_forward_loss_uses_same_response_mask_no_grad(self):
        import torch
        from .v1_gradient_worker import compute_response_mean_nll
        class TinyModel:
            def __call__(self, input_ids, attention_mask, labels):
                self.grad_enabled = torch.is_grad_enabled()
                logits = torch.tensor([[[0., 2.], [2., 0.], [0., 2.]]])
                loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1,2), labels[:,1:].reshape(-1), ignore_index=-100)
                return type("Output", (), {"loss": loss})()
        model = TinyModel()
        value, count = compute_response_mean_nll(model, torch.tensor([[0,1,0]]), torch.tensor([[-100,1,0]]))
        self.assertEqual(count, 2)
        self.assertAlmostEqual(value, math.log1p(math.exp(-2)), places=6)
        self.assertFalse(model.grad_enabled)


if __name__ == "__main__": unittest.main()
