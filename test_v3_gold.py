from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

import httpx
from pydantic import ValidationError

from .v3_gold.client import DeepSeekClient, ProviderFatal
from .v3_gold.consensus import establish_consensus
from .v3_gold.contracts import (
    Proposal,
    RawSolve,
    SolverConfig,
    StructuralPrecheck,
    StructuralReview,
    derive_review_codes,
    parse_strict_json,
    structural_decision,
)
from .v3_gold.equivalence import compare_answers
from .v3_gold.parsing import parse_solve, unwrap_boxed
from .v3_gold.pipeline import CandidateResult, evaluate_candidate, reliability_score
from .v3_gold.prompts import build_payload, raw_request_key
from .v3_gold.store import BudgetExceeded, Store
from .regenerate_v3_runtime import (
    AsyncContentChat,
    ChatEndpoint,
    ProposalRecord,
    RegenerateV3ReliabilityRuntime,
    V3ProtocolFailure,
)


def _exposition(answer: str = "1/2", status: str = "SOLVED") -> str:
    final = "\\boxed{" + answer + "}" if status == "SOLVED" else "null"
    return (
        "SOLUTION:\nThere are two equiprobable outcomes and exactly one favorable "
        "outcome, hence the probability is one half.\n"
        f"FINAL_STATUS: {status}\nFINAL_ANSWER: {final}\nEND_SOLUTION"
    )


def _raw(role: str, answer: str = "1/2", **changes) -> RawSolve:
    row = {
        "role": role,
        "problem_id": "problem123",
        "request_key": "request" + role,
        "response_id": "response" + role,
        "requested_model": "deepseek-v4-flash",
        "returned_model": "deepseek-v4-flash",
        "finish_reason": "stop",
        "content": _exposition(answer),
        "reasoning_content": "private channel",
        "raw_response": {},
    }
    row.update(changes)
    return RawSolve(**row)


def _proposal_dict() -> dict:
    return {
        "problem": "A fair coin is tossed. What is the probability of heads?",
        "answer_type": "RATIONAL",
        "certificate": {
            "dependency": "A_TO_B",
            "skill_a_role": "Count favorable outcomes",
            "skill_b_role": "Normalize the probability",
            "bridge_quantity": "favorable outcome count",
            "merge_operation": None,
            "expected_failure_without_a": "The numerator is unknown",
            "expected_failure_without_b": "The count is not normalized",
            "independent_subproblems": False,
        },
    }


def _trace(**changes) -> dict:
    row = {
        "readable": True,
        "observed_dependency": "A_TO_B",
        "dependency_edges": [{"producer": "A", "consumer": "B",
                              "quantity": "favorable count", "evidence": "count enters ratio"}],
        "skill_a_use": "USED",
        "skill_b_use": "USED",
        "a_evidence": ["count"],
        "b_evidence": ["ratio"],
        "dependency_evidence": ["count enters ratio"],
    }
    row.update(changes)
    return row


def _review(**changes) -> StructuralReview:
    row = {
        "solution_1": _trace(),
        "solution_2": _trace(),
        "trajectory_consistency": "CONSISTENT",
        "consistency_evidence": ["Both compute a count then a probability ratio."],
        "diagnostic": "No unrelated topic or contradiction is introduced.",
    }
    row.update(changes)
    return StructuralReview(**row)


def _payload(role: str, answer: str = "1/2") -> dict:
    return {
        "id": "api-response-" + role,
        "model": "deepseek-v4-flash",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": _exposition(answer),
                    "reasoning_content": "private reasoning",
                },
            }
        ],
        "usage": {"total_tokens": 300},
    }


class V3GoldTests(unittest.TestCase):
    def test_exact_equivalence(self):
        cases = (
            ("1/2", "0.5", "EQUIVALENT"),
            (r"\frac{2}{4}", r"\dfrac{1}{2}", "EQUIVALENT"),
            ("1/3", "0.333", "NOT_EQUIVALENT"),
            ("50%", "0.5", "UNRESOLVED"),
            ("x=0.5", "0.5", "UNRESOLVED"),
            ("1/0", "1/0", "UNRESOLVED"),
        )
        for left, right, expected in cases:
            with self.subTest(left=left, right=right):
                self.assertEqual(
                    compare_answers(left, right, "RATIONAL").status,
                    expected,
                )

    def test_integer_contract(self):
        self.assertEqual(compare_answers("1/2", "0.5", "INTEGER").status, "UNRESOLVED")
        self.assertEqual(compare_answers("2/1", "2", "INTEGER").status, "EQUIVALENT")

    def test_content_only_and_truncation(self):
        hidden = _raw("A", content="", reasoning_content=_exposition())
        self.assertEqual(parse_solve(hidden).status, "PROTOCOL_FAILED")
        self.assertEqual(parse_solve(_raw("A", finish_reason="length")).status, "TRUNCATED")

    def test_box_parser(self):
        self.assertEqual(unwrap_boxed(r"\boxed{\frac{1}{2}}"), r"\frac{1}{2}")
        with self.assertRaises(ValueError):
            unwrap_boxed(r"\boxed{1} or \boxed{2}")

    def test_pair_semantics(self):
        pair = establish_consensus(_raw("A"), _raw("B", "0.5"), "RATIONAL")
        self.assertEqual(pair.status, "CONSENSUS_PASS")
        self.assertEqual(pair.evidence_level, "TWO_BLIND_SAME_MODEL")
        self.assertEqual(
            establish_consensus(_raw("A"), _raw("B", "1/3"), "RATIONAL").status,
            "DISAGREEMENT",
        )
        self.assertEqual(
            establish_consensus(
                _raw("A"),
                _raw("B", response_id="responseA"),
                "RATIONAL",
            ).status,
            "PAIR_NOT_DISTINCT",
        )

    def test_strict_proposal(self):
        row = _proposal_dict()
        row["candidate_answer"] = "1/2"
        with self.assertRaises(ValidationError):
            parse_strict_json(json.dumps(row), Proposal)
        with self.assertRaises(ValueError):
            parse_strict_json('{"problem":"one","problem":"two"}', Proposal)

    def test_strict_boolean(self):
        row = _proposal_dict()
        row["certificate"]["independent_subproblems"] = "false"
        with self.assertRaises(ValidationError):
            Proposal.model_validate(row, strict=True)

    def test_diagnostic_words_do_not_override_fields(self):
        self.assertEqual(structural_decision(_review(), "A_TO_B"), "STRUCTURE_PASS")
        failed = _review(solution_2=_trace(skill_b_use="NOT_USED"))
        self.assertEqual(structural_decision(failed, "A_TO_B"), "STRUCTURE_REJECT")

    def test_visible_solution_whitespace_compatibility(self):
        for content in (
            _exposition().replace("\n", "  \r\n"),
            _exposition().replace("SOLUTION:\n", "SOLUTION: "),
            _exposition().replace("\n", "\t\n"),
        ):
            with self.subTest(content=content):
                raw = _raw("A", content=content)
                parsed = parse_solve(raw)
                self.assertEqual(parsed.status, "SOLVED")
                self.assertEqual(parsed.answer_text, "1/2")
                self.assertEqual(raw.content, content)  # Raw audit evidence stays intact.

    def test_format_compatibility_never_repairs_semantics(self):
        for content in (
            _exposition().replace("END_SOLUTION", ""),
            _exposition() + "\nFINAL_ANSWER: \\boxed{2}",
            _exposition().replace("FINAL_STATUS: SOLVED", "FINAL_STATUS: MAYBE"),
            _exposition().replace("SOLUTION:\n", ""),
            _exposition().replace("FINAL_ANSWER: \\boxed{1/2}", "FINAL_ANSWER: 1/2"),
            _exposition().replace("END_SOLUTION", "END_SOLUTION\nextra text"),
            _exposition(status="AMBIGUOUS").replace("FINAL_ANSWER: null", "FINAL_ANSWER: \\boxed{1}"),
        ):
            self.assertEqual(parse_solve(_raw("A", content=content)).status, "PROTOCOL_FAILED")
        content = _exposition().replace("\n", "  \n")
        self.assertEqual(parse_solve(_raw("A", content=content, finish_reason="length")).status, "TRUNCATED")
        self.assertEqual(parse_solve(_raw("A", content="", reasoning_content=content)).status, "PROTOCOL_FAILED")
        pair = establish_consensus(_raw("A", content=content), _raw("B", "1/3"), "RATIONAL")
        self.assertEqual(pair.status, "DISAGREEMENT")

    def test_count_then_probability_accepts_any_requested_direction(self):
        # Regression: all three previously accepted B_TO_A examples used this
        # hypergeometric count -> probability route (boxes, cards, committees).
        for evidence in (
            "C(3,2)*C(4,1)*C(3,2)=36; probability=36/C(10,5)",
            "C(13,2)*C(39,3) divided by C(52,5)",
            "C(10,2)*C(8,2)=1260; probability=1260/C(18,4)",
        ):
            review = _review(solution_1=_trace(dependency_evidence=[evidence]))
            self.assertEqual(structural_decision(review, "A_TO_B"), "STRUCTURE_PASS")
            for requested in ("B_TO_A", "JOINT"):
                self.assertEqual(structural_decision(review, requested), "STRUCTURE_PASS")

    def test_legacy_opt_in_direction_check(self):
        trace = _trace(observed_dependency="B_TO_A")
        self.assertEqual(structural_decision(_review(solution_1=trace, solution_2=trace), "B_TO_A", enforce_direction=True), "STRUCTURE_REJECT")
        trace = _trace(observed_dependency="B_TO_A", dependency_edges=[{
            "producer": "B", "consumer": "A", "quantity": "probability-derived constraint",
            "evidence": "probability determines the admissible parameter for enumeration",
        }])
        self.assertEqual(structural_decision(_review(solution_1=trace, solution_2=trace), "B_TO_A", enforce_direction=True), "STRUCTURE_PASS")
        for changes in ({"dependency_edges": []}, {"observed_dependency": "UNSURE"}):
            unsure = _review(solution_1=_trace(**changes), solution_2=_trace(**changes))
            self.assertNotEqual(structural_decision(unsure, "A_TO_B", enforce_direction=True), "STRUCTURE_PASS")

    def test_legacy_review_requires_new_audit(self):
        legacy = {"observed_dependency": "A_TO_B", "dependency_edges": [],
                  "direction": "SUPPORTED", "failure_codes": []}
        with self.assertRaises(ValidationError):
            StructuralReview.model_validate(legacy)

    def test_consistent_probability_only_does_not_support_joint_weakness(self):
        trace = _trace(skill_a_use="NOT_USED", a_evidence=[],
                       observed_dependency="NO_CROSS_SKILL_FLOW", dependency_edges=[],
                       dependency_evidence=["Only conditional probability multiplication is used."])
        review = _review(solution_1=trace, solution_2=trace)
        self.assertEqual(structural_decision(review, "A_TO_B"), "STRUCTURE_REJECT")
        self.assertIn("SOLUTION_1_SKILL_A_NOT_USED", derive_review_codes(review, "A_TO_B"))

    def test_count_vs_probability_only_is_inconsistent_even_if_flag_says_consistent(self):
        trace = _trace(skill_a_use="NOT_USED", a_evidence=[],
                       observed_dependency="NO_CROSS_SKILL_FLOW", dependency_edges=[])
        review = _review(solution_2=trace, trajectory_consistency="CONSISTENT")
        self.assertEqual(structural_decision(review, "A_TO_B"), "STRUCTURE_REJECT")
        self.assertIn("TRAJECTORY_INCONSISTENT", derive_review_codes(review, "A_TO_B"))

    def test_different_counting_derivations_can_share_trajectory(self):
        left = _trace(a_evidence=["Count winning dice outcomes directly."],
                      dependency_edges=[{"producer": "A", "consumer": "B",
                                         "quantity": "winning count", "evidence": "91/216"}])
        right = _trace(a_evidence=["Count losing outcomes and take the complement."],
                       dependency_edges=[{"producer": "A", "consumer": "B",
                                          "quantity": "losing count", "evidence": "1-125/216"}])
        review = _review(solution_1=left, solution_2=right)
        self.assertEqual(structural_decision(review, "A_TO_B"), "STRUCTURE_PASS")

    def test_no_universal_shortcut_search_or_codes_in_schema(self):
        from .v3_gold.verifier_adapter import REVIEW_SYSTEM
        schema = StructuralReview.model_json_schema()["properties"]
        for name in ("shortcut", "direction", "dependency", "failure_codes", "math_concern"):
            self.assertNotIn(name, schema)
        self.assertIn("invent a third solution", REVIEW_SYSTEM)
        # Descriptive prose is never scanned for a potential third solution.
        self.assertEqual(structural_decision(_review(
            diagnostic="An unprovided shortcut may exist; no universal necessity proof."
        ), "A_TO_B"), "STRUCTURE_PASS")

    def test_direction_consistency_is_diagnostic_only(self):
        self.assertEqual(structural_decision(_review(trajectory_consistency="INCONSISTENT"),
                                             "A_TO_B"), "STRUCTURE_PASS")
        self.assertEqual(structural_decision(_review(trajectory_consistency="UNSURE"),
                                             "A_TO_B"), "STRUCTURE_PASS")
        self.assertEqual(structural_decision(_review(consistency_evidence=[" "]),
                                             "A_TO_B"), "STRUCTURE_REVIEW")

    def test_joint_has_no_redundant_direction_status(self):
        trace = _trace(observed_dependency="JOINT", dependency_edges=[],
                       dependency_evidence=["The written argument interweaves A and B in one coupled construction."])
        review = _review(solution_1=trace, solution_2=trace)
        self.assertEqual(structural_decision(review, "JOINT"), "STRUCTURE_PASS")

    def test_payload_blindness(self):
        config = SolverConfig()
        left = build_payload("Find 1+1.", "INTEGER", "A", config)
        right = build_payload("Find 1+1.", "INTEGER", "B", config)
        self.assertEqual(left["messages"][1], right["messages"][1])
        self.assertNotEqual(left["messages"][0], right["messages"][0])
        for name in ("temperature", "top_p", "seed", "n", "tools"):
            self.assertNotIn(name, left)
        self.assertNotEqual(
            raw_request_key("p", "A", left, config),
            raw_request_key("p", "B", right, config),
        )

    def test_persisted_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gold.sqlite"
            store = Store(path)
            store.reserve_http("run", "a", 0, 2)
            store.reserve_http("run", "b", 0, 2)
            with self.assertRaises(BudgetExceeded):
                store.reserve_http("run", "c", 0, 2)
            store.close()
            reopened = Store(path)
            with self.assertRaises(BudgetExceeded):
                reopened.reserve_http("run", "d", 0, 2)
            reopened.close()

    def test_fixed_denominator(self):
        good = CandidateResult("s0", "p0", "STRUCTURE_PASS", True, True, True, True)
        bad = [
            CandidateResult(f"s{i}", "", "SCHEMA_REJECT", False, False, False, False)
            for i in range(1, 8)
        ]
        result = reliability_score([good] + bad, 8)
        self.assertAlmostEqual(result["combined_score"], 1 / 8)
        with self.assertRaises(ValueError):
            reliability_score([good], 8)

    def test_http_pair_and_cache(self):
        async def exercise(path: Path):
            calls = []

            async def handler(request):
                body = json.loads(request.content)
                calls.append(body)
                role = "A" if "constructively" in body["messages"][0]["content"] else "B"
                return httpx.Response(200, json=_payload(role))

            http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            store = Store(path)
            client = DeepSeekClient(
                SolverConfig(), store, "run", http_client=http, api_key="TEST_ONLY"
            )
            first = await client.solve_pair("Coin probability?", "RATIONAL")
            second = await client.solve_pair("Coin probability?", "RATIONAL")
            self.assertEqual(first[0].response_id, second[0].response_id)
            self.assertEqual(len(calls), 2)
            self.assertEqual(store.snapshot("run"), {"HTTP_200": 2})
            await http.aclose()
            store.close()

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(exercise(Path(directory) / "api.sqlite"))

    def test_no_semantic_retry_for_bad_content(self):
        async def exercise(path: Path):
            calls = 0

            async def handler(request):
                nonlocal calls
                calls += 1
                row = _payload("A")
                row["choices"][0]["message"]["content"] = "bad"
                return httpx.Response(200, json=row)

            http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            store = Store(path)
            client = DeepSeekClient(
                SolverConfig(), store, "run", http_client=http, api_key="TEST_ONLY"
            )
            raw = await client.solve("Coin probability?", "RATIONAL", "A")
            self.assertEqual(parse_solve(raw).status, "PROTOCOL_FAILED")
            await client.solve("Coin probability?", "RATIONAL", "A")
            self.assertEqual(calls, 1)
            await http.aclose()
            store.close()

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(exercise(Path(directory) / "api.sqlite"))

    def test_auth_is_not_retried(self):
        async def exercise(path: Path):
            calls = 0

            async def handler(request):
                nonlocal calls
                calls += 1
                return httpx.Response(401, json={"error": "redacted"})

            http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            store = Store(path)
            client = DeepSeekClient(
                SolverConfig(), store, "run", http_client=http, api_key="TEST_ONLY"
            )
            with self.assertRaises(ProviderFatal):
                await client.solve("Find 1+1.", "INTEGER", "A")
            self.assertEqual(calls, 1)
            await http.aclose()
            store.close()

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(exercise(Path(directory) / "api.sqlite"))

    def test_unsure_precheck_routes_to_gold(self):
        async def exercise(path: Path):
            async def handler(request):
                body = json.loads(request.content)
                role = "A" if "constructively" in body["messages"][0]["content"] else "B"
                return httpx.Response(200, json=_payload(role))

            class Verifier:
                async def precheck(self, proposal, context):
                    return StructuralPrecheck(
                        status="UNSURE", codes=[], evidence=[], diagnostic="unsure"
                    )

                async def review(self, proposal, pair, context):
                    return _review()

            http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            store = Store(path)
            client = DeepSeekClient(
                SolverConfig(), store, "run", http_client=http, api_key="TEST_ONLY"
            )
            result = await evaluate_candidate(
                "slot0", Proposal(**_proposal_dict()), {}, client, Verifier()
            )
            self.assertTrue(result.gold_pass)
            self.assertTrue(result.structure_pass)
            await http.aclose()
            store.close()

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(exercise(Path(directory) / "api.sqlite"))

    def test_two_blind_solves_then_exactly_one_trajectory_api(self):
        from .v3_gold.verifier_adapter import JsonVerifierAdapter

        async def exercise(path):
            events = []

            async def handler(request):
                body = json.loads(request.content)
                role = "A" if "constructively" in body["messages"][0]["content"] else "B"
                events.append("solve_" + role)
                self.assertNotIn("certificate", body["messages"][1]["content"])
                return httpx.Response(200, json=_payload(role))

            async def review_backend(messages):
                self.assertEqual(set(events), {"solve_A", "solve_B"})
                self.assertEqual(len(events), 2)
                events.append("trajectory_review")
                content = json.loads(messages[1]["content"])
                self.assertIn("solution_1", content)
                self.assertIn("solution_2", content)
                self.assertNotIn("certificate_claim", content)
                # An inconsistent review is final; no new semantic solve/review.
                return _review(trajectory_consistency="INCONSISTENT").model_dump_json()

            adapter = JsonVerifierAdapter(review_backend)

            class Verifier:
                async def precheck(self, proposal, context):
                    return StructuralPrecheck(status="PASS", codes=[], evidence=[], diagnostic="fixture")

                async def review(self, proposal, pair, context):
                    return await adapter.review(proposal, pair, context)

            http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            store = Store(path)
            client = DeepSeekClient(SolverConfig(), store, "run", http_client=http, api_key="TEST_ONLY")
            try:
                result = await evaluate_candidate("s", Proposal(**_proposal_dict()), {
                    "skill_a": "COMB_ENUM", "skill_b": "PROBABILITY", "dependency_hypothesis": "A_TO_B",
                }, client, Verifier())
                self.assertEqual(result.terminal_status, "STRUCTURE_PASS")
                self.assertTrue(result.gold_pass)
                self.assertEqual(events[-1], "trajectory_review")
                self.assertEqual(len(events), 3)
            finally:
                await http.aclose()
                store.close()

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(exercise(Path(directory) / "gold.sqlite"))

    def test_content_chat_caches_completed_protocol_failure(self):
        async def exercise(directory: Path):
            calls = 0

            async def handler(request):
                nonlocal calls
                calls += 1
                return httpx.Response(
                    200,
                    json={
                        "id": "bad-response",
                        "model": "local-editor",
                        "choices": [
                            {
                                "finish_reason": "length",
                                "message": {
                                    "content": "{\"problem\": \"partial\"}",
                                    "reasoning_content": "private",
                                },
                            }
                        ],
                    },
                )

            http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            client = AsyncContentChat(
                ChatEndpoint("http://local/v1", "local-editor", "dummy"),
                directory,
                http_client=http,
            )
            messages = [{"role": "user", "content": "generate"}]
            with self.assertRaises(V3ProtocolFailure):
                await client(messages)
            with self.assertRaises(V3ProtocolFailure):
                await client(messages)
            self.assertEqual(calls, 1)
            rows = list(directory.glob("*.json"))
            self.assertEqual(len(rows), 1)
            saved = json.loads(rows[0].read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "PROTOCOL_FAILED")
            self.assertIn("raw_response", saved)
            await http.aclose()

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(exercise(Path(directory)))

    def test_cross_hypothesis_duplicates_all_receive_zero_credit(self):
        proposal = Proposal(**_proposal_dict())
        left = ProposalRecord("a", "SCHEMA_PASS", proposal)
        right = ProposalRecord("b", "SCHEMA_PASS", proposal)
        runtime = object.__new__(RegenerateV3ReliabilityRuntime)
        rows = runtime.reject_cross_hypothesis_duplicates(
            [("A_TO_B", [left]), ("JOINT", [right])]
        )
        self.assertEqual(rows[0][1][0].status, "CROSS_HYPOTHESIS_DUPLICATE")
        self.assertEqual(rows[1][1][0].status, "CROSS_HYPOTHESIS_DUPLICATE")


if __name__ == "__main__":
    unittest.main()
