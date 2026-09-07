import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch, AsyncMock

import httpx

from .regenerate_schema import GeneratorProgram
from .v3_gold.r61_optimizer import ProgramPatch, parse_patch, apply_patch, repair_prompt, optimize
from .v3_gold.r61_trace import summarize, failure, rank_complete, scored_result
from .v3_gold.behavioral_difficulty import stage_result
from .test_r6_behavioral import trace


def parent():
    return GeneratorProgram.model_validate_json(json.dumps({
        "schema_version":1,"anchor":{"policy":"cluster_representative","correct_count":4,"incorrect_count":0,"diversity_policy":"cluster_balanced"},
        "synthesis":{"constructors":[{"type":"COMPOSE","mode":"A_TO_B"}]},
        "representation":{"mode":"mixed"},"reasoning":{"depth_band":"medium","max_new_macro_dependencies":1},
        "novelty":{"band":"medium","require_new_structure":True},"answer_space":{"allowed_types":["INTEGER","RATIONAL"]},
        "output":{"attempted_candidates":16,"require_complete_solution":True}}))


def patch_row():
    return {"block":"reasoning","old_value":{"depth_band":"medium","max_new_macro_dependencies":1},
            "new_value":{"depth_band":"high","max_new_macro_dependencies":1},"reason":"Increase a necessary dependency modestly."}


class R61Tests(unittest.TestCase):
    def test_direction_change_is_allowed(self):
        p = parent()
        old = p.model_dump(mode="json")["synthesis"]
        child = apply_patch(p,ProgramPatch(block="synthesis",old_value=old,
            new_value={"constructors":[{"type":"COMPOSE","mode":"B_TO_A"}]},reason="Use reversed skill flow."))
        self.assertEqual(child.synthesis.constructors[0].mode,"B_TO_A")
    def test_inactive_anchor_and_depth_budget_rejected(self):
        from .v3_gold.r61_generation import validate_effect
        p = parent()
        row = p.model_dump(mode="json")
        row["anchor"]["policy"] = "boundary_contrast"
        child = GeneratorProgram.model_validate_json(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "MUTATION_NO_EFFECT"):
            validate_effect(p, child)
        with self.assertRaises(ValueError):
            ProgramPatch(block="anchor", old_value=p.model_dump(mode="json")["anchor"],
                         new_value=row["anchor"], reason="Try boundary anchors.")
        mutation = patch_row()
        mutation["new_value"] = {"depth_band":"medium", "max_new_macro_dependencies":2}
        with self.assertRaisesRegex(ValueError, "MUTATION_NO_EFFECT"):
            apply_patch(p, ProgramPatch(**mutation))
        mutation["new_value"]["depth_band"] = "high"
        with self.assertRaisesRegex(ValueError, "INACTIVE_GENERATION_FIELD"):
            apply_patch(p, ProgramPatch(**mutation))

    def test_real_renderer_effect_guard(self):
        from .v3_gold.r61_generation import generation_effect
        p = parent()
        child = apply_patch(p, ProgramPatch(**patch_row()))
        self.assertEqual(generation_effect(p, child)["changed_slots"], 16)
        # Regression against a future renderer that accidentally stops consuming a field.
        with patch("Aevolve.v3_gold.r61_generation._proposal_prompt", return_value="same input"):
            with self.assertRaisesRegex(ValueError, "MUTATION_NO_EFFECT"):
                apply_patch(p, ProgramPatch(**patch_row()))

    def test_openevolve_failure_cannot_become_minus_one(self):
        from openevolve.evaluator import Evaluator
        evaluator = object.__new__(Evaluator)
        with patch.dict("os.environ",{"AEVOLVE_R6_CONFIG":"r61.json"}):
            with self.assertRaisesRegex(RuntimeError,"INFRA_FAILED"):
                evaluator._failure_metrics()

    def test_smoke_failed_optimizer_never_starts_gpu(self):
        from .v3_gold import r61_smoke
        p = parent()
        summary = summarize([trace(8,0)]*9+[trace(0,0,8)]*3,16)
        metrics = {"schema_yield":1.,"gold_consensus_yield":.75,"structure_yield":.75}
        source = {"context":{k:"frozen" for k in ("lineage_id","weakness_ids","weakness_description","dependency_hypothesis")}}
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(output=Path(tmp)/"out",parent_root=Path(tmp),config=Path(tmp)/"cfg.json",stage="smoke")
            args.config.write_text('{"allow_paid_api":true,"optimizer":{}}')
            with patch.object(r61_smoke,"import_parent",return_value=(p,metrics,summary,source,{})), \
                 patch.object(r61_smoke,"resolve_config",side_effect=lambda c:c), \
                 patch.object(r61_smoke,"check_protocol"), \
                 patch.object(r61_smoke,"optimize",AsyncMock(return_value=failure("MUTATION_FAILED","bad patch"))), \
                 patch("Aevolve.v3_gold.r6_runtime.evaluate_live",new_callable=AsyncMock) as gpu:
                result = asyncio.run(r61_smoke.run(args))
                self.assertEqual(result["evaluation_status"],"MUTATION_FAILED")
                self.assertIsNone(result["child"])
                gpu.assert_not_called()

    def test_smoke_identical_inputs_never_start_gpu(self):
        from .v3_gold import r61_smoke
        p = parent()
        summary = summarize([trace(8,0)]*9,16)
        metrics = {"schema_yield":1.,"gold_consensus_yield":.75,"structure_yield":.75}
        source = {"context":{k:"frozen" for k in ("lineage_id","weakness_ids","weakness_description","dependency_hypothesis")}}
        mutation = {"evaluation_status":"COMPLETE", "child":p.model_dump(mode="json")}
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(output=Path(tmp)/"out",parent_root=Path(tmp),config=Path(tmp)/"cfg.json",stage="smoke")
            args.config.write_text('{"allow_paid_api":true,"optimizer":{},"context_path":"unused"}')
            with patch.object(r61_smoke,"import_parent",return_value=(p,metrics,summary,source,{})), \
                 patch.object(r61_smoke,"resolve_config",side_effect=lambda c:c), \
                 patch.object(r61_smoke,"check_protocol"), \
                 patch.object(r61_smoke.LineageContext,"read",return_value=None), \
                 patch.object(r61_smoke,"optimize",AsyncMock(return_value=mutation)), \
                 patch("Aevolve.v3_gold.r6_runtime.evaluate_live",new_callable=AsyncMock) as gpu:
                result = asyncio.run(r61_smoke.run(args))
                self.assertEqual(result["child_status"],"MUTATION_NO_EFFECT")
                self.assertIsNone(result["score"])
                self.assertEqual(json.loads((args.output/"generation_effect.json").read_text())["changed_slots"],0)
                gpu.assert_not_called()

    def test_weighted_score_matches_real_evaluation_interface(self):
        from .v3_gold.behavioral_difficulty import evaluation_result
        summary = summarize([trace(7,1)]*4,16)
        result = scored_result(stage_result("DIFFICULTY_POSITIONING",summary,
            {"evaluation_status":"COMPLETE","structure_yield":.25}))
        evaluated = evaluation_result(result)
        self.assertEqual(evaluated.metrics["combined_score"],.125)
        self.assertEqual(evaluated.metrics["moderate_difficulty_yield"],.25)
        self.assertTrue(json.loads(evaluated.artifacts["behavioral_difficulty"])["next_phase_allowed"])

    def test_strict_one_patch_and_old_value(self):
        p = parent()
        row = patch_row()
        self.assertNotEqual(apply_patch(p,ProgramPatch(**row)),p)
        row["old_value"]["depth_band"] = "low"
        with self.assertRaisesRegex(ValueError,"OLD_VALUE_MISMATCH"): apply_patch(p,ProgramPatch(**row))

    def test_noop_multiblock_and_prose_rejected(self):
        row = patch_row()
        row["new_value"] = row["old_value"]
        with self.assertRaisesRegex(ValueError,"NO_OP"): apply_patch(parent(),ProgramPatch(**row))
        for text in ("Analysis " + json.dumps(patch_row()),"```json\n"+json.dumps(patch_row())+"\n```",
                     json.dumps([patch_row(),patch_row()]),json.dumps({**patch_row(),"another_block":{}})):
            with self.assertRaises(ValueError): parse_patch(text)

    def test_repair_actual_parent(self):
        text = repair_prompt(parent(),"OLD_VALUE_MISMATCH","bad","representation")
        self.assertIn('{"mode": "mixed"}',text)
        self.assertNotIn('"symbolic"',text)
        self.assertIn("Do not change the chosen block: representation",text)

    def test_double_denominator(self):
        s = summarize([trace(8,0)]*9+[trace(0,0,8)]*3,16)
        self.assertEqual(s["feedback_code"],"DISTRIBUTION_TOO_EASY")
        self.assertEqual(s["too_easy_rate_resolved"],1.)
        self.assertEqual(s["too_easy_rate_attempted"],9/16)
        self.assertEqual((s["difficulty_measured_count"],s["difficulty_unresolved_count"],s["not_measured_count"]),(9,3,4))
        self.assertEqual(s["difficulty_positioning_score"],0.)

    def test_weights_and_promotion(self):
        s = summarize([trace(7,1),trace(4,4),trace(1,7),trace(0,0,8)],16)
        self.assertEqual(s["difficulty_positioning_score"],2/16)
        self.assertEqual(s["moderate_difficulty_yield"],3/16)
        self.assertFalse(s["difficulty_promotion_ready"])
        result = scored_result(stage_result("DIFFICULTY_POSITIONING",s,{"evaluation_status":"COMPLETE","structure_yield":.5}))
        self.assertEqual(result["metrics"]["combined_score"],2/16)
        self.assertFalse(result["next_phase_allowed"])

    def test_failures_not_ranked(self):
        rows = [failure("INFRA_FAILED","port busy"),failure("MUTATION_FAILED","bad patch"),
                {"evaluation_status":"COMPLETE","score":0.}]
        self.assertIsNone(rows[0]["score"])
        self.assertIsNone(rows[1]["score"])
        self.assertEqual(rank_complete(rows),[rows[2]])

    def test_optimizer_two_failures_and_raw_trace(self):
        requests = []
        def respond(request):
            body = json.loads(request.content); requests.append(body)
            return httpx.Response(200,json={"choices":[{"finish_reason":"length","message":{"content":"thinking about patch"}}],
                                          "usage":{"completion_tokens":2048}})
        async def run(root):
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                return await optimize(parent(),{}, {"api_base":"http://optimizer/v1","model":"optimizer"},root,http=client)
        with tempfile.TemporaryDirectory() as tmp:
            result = asyncio.run(run(Path(tmp)))
            self.assertEqual(result["evaluation_status"],"MUTATION_FAILED")
            self.assertIsNone(result["child"])
            self.assertIsNone(result["score"])
            self.assertEqual(len(requests),2)
            saved = json.loads(next(Path(tmp).glob("*/attempt_0.json")).read_text())
            self.assertEqual(saved["response"]["usage"]["completion_tokens"],2048)
            self.assertEqual(requests[0]["thinking"],{"type":"disabled"})
            # Failed optimizer protocol cache prevents accidental additional paid retries.
            asyncio.run(run(Path(tmp)))
            self.assertEqual(len(requests),2)

    def test_one_repair_then_valid_and_block_locked(self):
        responses = [patch_row(),patch_row()]
        responses[0]["old_value"]["depth_band"] = "low"
        requests = []
        def respond(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200,json={"choices":[{"finish_reason":"stop","message":{"content":json.dumps(responses[len(requests)-1])}}]})
        async def run(root):
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                return await optimize(parent(),{}, {"api_base":"http://optimizer/v1","model":"optimizer"},root,http=client)
        with tempfile.TemporaryDirectory() as tmp:
            result = asyncio.run(run(Path(tmp)))
            self.assertEqual(result["child_status"],"CHILD_VALID")
            self.assertIn("Do not change the chosen block: reasoning",requests[1]["messages"][-1]["content"])

    def test_http_error_infra_not_mutation(self):
        async def run(root):
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req:httpx.Response(503))) as client:
                return await optimize(parent(),{}, {"api_base":"http://optimizer","model":"optimizer"},root,http=client)
        with tempfile.TemporaryDirectory() as tmp:
            result = asyncio.run(run(Path(tmp)))
            self.assertEqual(result["evaluation_status"],"INFRA_FAILED")
            self.assertIsNone(result["score"])


if __name__ == "__main__": unittest.main()
