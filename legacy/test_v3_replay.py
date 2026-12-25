from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from .test_v3_gold import _proposal_dict, _raw, _review
from .v3_gold.contracts import Proposal, derive_review_codes
from .v3_gold.replay import load_replay, recheck_structure, run, summarize
from .v3_gold.store import Store
from .v3_gold.supervision import export_sft_record
from .regenerate_v3_runtime import V3EvaluationIncomplete


def fixture(root: Path) -> Path:
    source = root / "source" / "lineages" / "test" / "reliability"
    source.mkdir(parents=True)
    (source.parent / "lineage_context.json").write_text(json.dumps({
        "lineage_id": "COMB_ENUM+PROBABILITY", "weakness_ids": ["COMB_ENUM", "PROBABILITY"],
        "weakness_description": "Counting and probability",
    }), encoding="utf-8")
    pd = _proposal_dict()
    pd["certificate"]["dependency"] = "B_TO_A"
    proposal = Proposal.model_validate(pd)
    store = Store(source / "v3_gold.sqlite")
    raws = []
    for role in ("A", "B"):
        raw = _raw(role, problem_id=proposal.problem_id)
        raw = raw.model_copy(update={"content": raw.content.replace("\n", "  \n")})
        store.claim(raw.request_key, "fixture")
        store.save_raw(raw.request_key, raw)
        raws.append(raw)
    store.close()
    old = {
        "lineage_id": "COMB_ENUM+PROBABILITY", "hypothesis": "B_TO_A",
        "program": {"output": {"attempted_candidates": 2}},
        "metrics": {"structure_yield": 0.5},
        "proposals": [{"slot_id": "slot0", "proposal": pd}, {"slot_id": "slot1", "proposal": None}],
        "results": [{"slot_id": "slot0", "terminal_status": "STRUCTURE_PASS",
                     "gold_status": "CONSENSUS_PASS", "review": {"direction": "SUPPORTED"},
                     "pair": {"a": {"response_id": raws[0].response_id},
                              "b": {"response_id": raws[1].response_id}}},
                    {"slot_id": "slot1", "terminal_status": "SCHEMA_REJECT"}],
    }
    (source / "B_TO_A.program_result.json").write_text(json.dumps(old), encoding="utf-8")
    return source


def args_for(source: Path, output: Path) -> argparse.Namespace:
    return argparse.Namespace(source=source, output=output, recheck_structure=False,
                              allow_paid_api=False, resume=False,
                              verifier_api_base="https://api.deepseek.com/v1",
                              verifier_model="deepseek-v4-flash", verifier_max_tokens=16384,
                              provider_epoch="test")


class V3ReplayTests(unittest.TestCase):
    def test_offline_reads_only_and_keeps_denominator(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = fixture(root)
            before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
            args = args_for(source, root / "audit")
            with patch("httpx.AsyncClient", side_effect=AssertionError("offline must not create HTTP client")):
                result = asyncio.run(run(args))
            self.assertEqual(result["gold_api_calls"], 0)
            self.assertEqual(result["summary"][0]["gold_consensus_yield"], 0.5)
            self.assertIsNone(result["summary"][0]["structure_yield"])
            self.assertEqual(result["programs"][0]["results"][0]["original_review"], {"direction": "SUPPORTED"})
            self.assertFalse(result["next_phase_allowed"])
            self.assertEqual(before, {p: p.read_bytes() for p in before})
            self.assertEqual(len((root / "audit" / "review_queue.jsonl").read_text().splitlines()), 1)

    def test_refuse_inplace_and_changed_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = fixture(root)
            with self.assertRaises(ValueError):
                asyncio.run(run(args_for(source, source / "audit")))
            args = args_for(source, root / "audit")
            asyncio.run(run(args))
            with self.assertRaises(ValueError):
                asyncio.run(run(args))
            args.resume = True
            asyncio.run(run(args))
            context_path = source.parent / "lineage_context.json"
            context = json.loads(context_path.read_text())
            context["weakness_description"] += " changed"
            context_path.write_text(json.dumps(context))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                asyncio.run(run(args))

    def test_incomplete_source_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = fixture(Path(directory))
            path = source / "B_TO_A.program_result.json"
            data = json.loads(path.read_text())
            data["program"]["output"]["attempted_candidates"] = 3
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                load_replay(source)

    def test_recheck_accepts_other_direction_with_both_skills(self):
        with tempfile.TemporaryDirectory() as directory:
            programs, _ = load_replay(fixture(Path(directory)))
            calls = []

            async def backend(messages):
                calls.append(messages)
                content = json.loads(messages[1]["content"])
                self.assertEqual(content["lineage"]["skill_a"], "COMB_ENUM")
                self.assertEqual(content["lineage"]["skill_b"], "PROBABILITY")
                self.assertNotIn("dependency_hypothesis", content["lineage"])
                self.assertNotIn("certificate_claim", content)
                self.assertIn("solution_1", content)
                self.assertIn("solution_2", content)
                self.assertIn("counting favorable/total outcomes", messages[0]["content"])
                self.assertIn("solution_1", content["response_schema"]["required"])
                return _review().model_dump_json()

            asyncio.run(recheck_structure(programs, backend))
            self.assertEqual(len(calls), 1)
            row = programs[0]["results"][0]
            self.assertEqual(row["terminal_status"], "STRUCTURE_PASS")
            self.assertTrue(row["structure_pass"])
            self.assertEqual(summarize(programs)[0]["structure_yield"], 0.5)
            # Training export also accepts a different direction.
            from .v3_gold.contracts import PairResult
            export_sft_record(Proposal.model_validate(row["proposal"]),
                                  PairResult.model_validate(row["pair"]), _review(), "lineage", "fingerprint")

    def test_transport_failure_stays_pending(self):
        with tempfile.TemporaryDirectory() as directory:
            programs, _ = load_replay(fixture(Path(directory)))

            async def backend(messages):
                raise V3EvaluationIncomplete("mock transport failure")

            asyncio.run(recheck_structure(programs, backend))
            self.assertEqual(programs[0]["results"][0]["terminal_status"], "STRUCTURE_RECHECK_INCOMPLETE")
            self.assertIsNone(summarize(programs)[0]["structure_yield"])

    def test_legacy_protocol_response_is_not_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            programs, _ = load_replay(fixture(Path(directory)))
            calls = []

            async def backend(messages):
                calls.append(messages)
                return '{"direction": "SUPPORTED"}'

            asyncio.run(recheck_structure(programs, backend))
            self.assertEqual(len(calls), 1)
            self.assertTrue(programs[0]["results"][0]["terminal_status"].startswith("POSTCHECK_PROTOCOL_REJECT"))

    def test_paid_recheck_requires_explicit_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = fixture(root)
            args = args_for(source, root / "audit")
            args.recheck_structure = True
            with self.assertRaisesRegex(ValueError, "allow-paid-api"):
                asyncio.run(run(args))
            self.assertFalse(args.output.exists())

    def test_remote_mode_mocked_resume_uses_review_cache(self):
        from .regenerate_v3_runtime import AsyncContentChat

        async def exercise(root):
            source = fixture(root)
            args = args_for(source, root / "audit")
            args.recheck_structure = args.allow_paid_api = True
            requests = []

            async def handler(request):
                requests.append(request)
                review = _review()
                return httpx.Response(200, json={
                    "id": "review-once", "model": "deepseek-v4-flash",
                    "choices": [{"finish_reason": "stop", "message": {"content": review.model_dump_json()}}],
                })

            http = httpx.AsyncClient(transport=httpx.MockTransport(handler))

            def factory(endpoint, trace_dir):
                return AsyncContentChat(endpoint, trace_dir, http_client=http)

            try:
                with patch.dict("os.environ", {"AEVOLVE_VERIFIER_API_KEY": "TEST_ONLY"}), \
                     patch("Aevolve.regenerate_v3_runtime.AsyncContentChat", side_effect=factory), \
                     patch("Aevolve.v3_gold.client.DeepSeekClient", side_effect=AssertionError("no new gold calls")):
                    first = await run(args)
                    args.resume = True
                    second = await run(args)
                self.assertEqual(first["evaluation_status"], "COMPLETE")
                self.assertEqual(first["verifier_api_calls"], 1)
                self.assertEqual(second["verifier_api_calls"], 0)
                self.assertEqual(len(requests), 1)
                self.assertEqual(second["summary"][0]["structure_pass_count"], 1)
                self.assertFalse(second["next_phase_allowed"])
                self.assertEqual(len(list((root / "audit" / "raw_verifier_calls").glob("*.json"))), 1)
            finally:
                await http.aclose()

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(exercise(Path(directory)))


if __name__ == "__main__":
    unittest.main()
