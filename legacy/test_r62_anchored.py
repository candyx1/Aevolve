import asyncio
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from .v3_gold import r62_anchored as r
from .v3_gold.behavioral_difficulty import candidate_trace
from .test_r61_optimizer import parent as program


def parent(p=1., identity="p"):
    records = [{"outcome":"CORRECT" if i<int(p*8) else "INCORRECT", "extracted_answer":"1" if i<int(p*8) else "2"} for i in range(8)]
    return {"parent_id":identity,"problem":"Count constrained paths, then compute an event probability.",
        "mechanism_summary":"Constrained count feeds probability.","behavior":"TOO_EASY" if p==1 else "TOO_HARD",
        "solve_rate":p,"records":records,"gold_answer":"1", "gold_verified":True,"structure_verified":True,
        "source_kind":"REAL_WEAKNESS","source_hash":"evidence","lineage_id":"A+B","dependency":"A_TO_B"}


def measured(p):
    return candidate_trace(parent(p)["records"],gold="1",gold_valid=True,structure_valid=True)


class R62Tests(unittest.TestCase):
    def test_parent_specific_challenge(self):
        easy = r.anchored_prompt("base",parent())
        hard = r.anchored_prompt("base",parent(0.))
        preferred = r.anchored_prompt("base",{**parent(),"behavior":"PREFERRED"})
        self.assertIn("at least as challenging",easy)
        self.assertNotIn("approximately the same difficulty",easy)
        self.assertIn("Modestly reduce",hard)
        self.assertNotIn("at least as challenging",hard)
        self.assertIn("approximately the same difficulty",preferred)

    def test_low_locality_does_not_hide_easy_evidence(self):
        rows = [{"relation":"DRIFTED","reward_eligible":False,"child_solve_rate":1.,
                 "child_region":"TOO_EASY","parent_behavior":"TOO_EASY","child_kbu":None,
                 "boundary_movement":0.} for _ in range(8)]
        for row in rows[3:]:
            row.update(child_solve_rate=None,child_region=None)
        summary = r.summarize_pairs(rows,8)
        self.assertEqual(summary["feedback_code"],"LOCALITY_AND_TOO_EASY")
        self.assertEqual(summary["difficulty_feedback_evidence"]["easy_rate_resolved"],1.)
        self.assertEqual(summary["movement_score"],0.)
        self.assertEqual(summary["boundary_positioned_yield"],0.)
        for row in rows:
            row.update(child_solve_rate=None,child_region=None)
        self.assertEqual(r.summarize_pairs(rows,8)["feedback_code"],"LOCALITY_REPAIR")
        for row in rows[:3]:
            row.update(child_solve_rate=0.,child_region="TOO_HARD")
        self.assertEqual(r.summarize_pairs(rows,8)["feedback_code"],"LOCALITY_AND_TOO_HARD")

    def test_distance_and_invalid_rates(self):
        self.assertEqual([r.boundary_distance(p) for p in (0,.25,.5,.75,1)], [.25,0,0,0,.25])
        for p in (None,True,-.1,1.1,float("nan")):
            with self.assertRaises(ValueError): r.boundary_distance(p)

    def test_only_exact_old_report_export_is_compatible(self):
        import hashlib
        cfg={"target":{"model":"fixed"}}
        original=r.target_protocol(cfg)
        source=Path(r.__file__).with_name("behavioral_difficulty.py").read_bytes()
        original["code_hashes"]["behavioral_difficulty.py"]=hashlib.sha256(
            source.replace(b', "measurement_protocol_hash") if k in result',b')')).hexdigest()
        self.assertTrue(r.compatible_parent_protocol(r.stable_hash(original),cfg))
        original["code_hashes"]["parsing.py"]="changed"
        self.assertFalse(r.compatible_parent_protocol(r.stable_hash(original),cfg))

    def test_parent_prompt_does_not_leak_wrong_trace_or_target_rate(self):
        p = parent()
        p.update({"records":["SECRET_WRONG_COT"],"gold_answer":"SECRET_GOLD"})
        text = r.anchored_prompt("ATOMIC",p)
        self.assertIn(p["problem"],text)
        self.assertNotIn("SECRET",text)
        self.assertNotIn("solve_rate",text)
        self.assertNotIn(p["mechanism_summary"],r.anchored_prompt("ATOMIC",p,"problem_only"))
        self.assertEqual(r.anchored_prompt("ATOMIC",p,"unanchored"),"ATOMIC")

    def test_fixed_mixed_pool_and_insufficient_hard(self):
        rows = [parent(1.,str(i)) for i in range(4)]
        with self.assertRaisesRegex(ValueError,"INSUFFICIENT"): r.freeze_pool(rows,"mixed")
        pool = r.freeze_pool(rows+[parent(0.,str(i+4)) for i in range(4)],"mixed")
        self.assertEqual([r.parent_for_slot(pool,i)["parent_id"] for i in range(16)],
                         [str(i//2) for i in range(16)])

    def test_relation_consistency(self):
        with self.assertRaises(ValueError):
            r.Relation(relation="RELATED_VALID",core_mechanism_preserved=False,too_close=False,drifted=False,brief_reason="bad")

    def test_relation_gate_denominator_negative_movement(self):
        pool = {"parents":[parent(),parent(0.,"hard"),parent(),parent()],"children_per_parent":1}
        reliable = {"proposals":[{"slot_id":str(i)} for i in range(4)]}
        candidates = [{"slot_id":str(i),"sample_id":str(i)} for i in range(3)]
        traces = [measured(.5),measured(.5),measured(.5)]
        relations = {str(i):{"relation":"RELATED_VALID" if i in (0,1) else "DRIFTED"} for i in range(4)}
        rows = r.pair_traces(reliable,pool,relations,candidates,traces)
        summary = r.summarize_pairs(rows,4)
        self.assertEqual(summary["movement_score"],.125)
        self.assertEqual(summary["boundary_positioned_yield"],.5)
        self.assertFalse(traces[2]["eligible_for_formal_kbu"])
        self.assertIsNone(rows[3]["child_solve_rate"])
        rows[0]["boundary_movement"] = -.125
        self.assertEqual(r.summarize_pairs(rows,4)["movement_score"],.0625)

    def test_unresolved_child_never_rewarded(self):
        t = measured(.5)
        t.update({"solve_rate_given_complete":None,"region":"COMPLETION_UNRESOLVED", "eligible_for_formal_kbu":False,"boundary_eligible":False})
        rows = r.pair_traces({"proposals":[{"slot_id":"s"}]}, {"parents":[parent()],"children_per_parent":1},
            {"s":{"relation":"RELATED_VALID"}},[{"slot_id":"s","sample_id":"c"}],[t])
        self.assertEqual(r.summarize_pairs(rows,1)["movement_score"],0)

    def test_load_pool_revalidates_target_and_evidence(self):
        cfg = {"target":{"model":"m"},"seed":42}
        context = SimpleNamespace(lineage_id="A+B",dependency_hypothesis="A_TO_B",probe_sample_ids=(),
                                  calibration_sample_ids=(),test_sample_ids=(),control_sample_ids=())
        p = parent()
        p["behavior_protocol_hash"] = r.stable_hash(r.target_protocol(cfg))
        pool = r.freeze_pool([p],"single")
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"pool.json"
            r.atomic_json(path,pool)
            self.assertEqual(r.load_pool(path,context,cfg,8),pool)
            with self.assertRaisesRegex(ValueError,"protocol mismatch"):
                r.load_pool(path,context,{"target":{"model":"other"}},8)
            pool["parents"][0]["solve_rate"] = .5
            with self.assertRaisesRegex(ValueError,"fingerprint mismatch"):
                r.atomic_json(path,pool)
                r.load_pool(path,context,cfg,8)

    def test_relation_protocol_failure_is_unresolved(self):
        from .regenerate_v3_runtime import V3ProtocolFailure
        backend = SimpleNamespace(complete=AsyncMock(side_effect=V3ProtocolFailure("length")),aclose=AsyncMock())
        with TemporaryDirectory() as tmp, patch("Aevolve.regenerate_v3_runtime.AsyncContentChat",return_value=backend):
            result = asyncio.run(r.review_relations({"proposals":[{"slot_id":"s","proposal":{"problem":"child"}}]},
                {"parents":[parent()],"children_per_parent":1},None,Path(tmp)))
            self.assertEqual(result["s"]["relation"],"UNRESOLVED")
            backend.aclose.assert_awaited_once()

    def test_live_relation_movement_integration(self):
        from contextlib import asynccontextmanager
        from .v3_gold import r6_runtime as live
        from .regenerate_v3_runtime import ChatEndpoint
        p = program()
        pool = {"parents":[parent()],"children_per_parent":16,"parent_pool_hash":"pool"}
        reliable = {"metrics":{"evaluation_status":"COMPLETE","structure_yield":1.},
            "proposals":[{"slot_id":str(i),"proposal":{"problem":f"new {i}","answer_type":"INTEGER"}} for i in range(16)],
            "results":[{"slot_id":str(i),"gold_pass":True,"structure_pass":True,"pair":{}} for i in range(16)]}
        context = SimpleNamespace(model_dump=lambda **kw:{})
        endpoint = {"api_base":"http://unused/v1","model":"m","max_tokens":100}
        cfg = {"trace_version":"R6.2","parent_pool_path":"pool","context_path":"ctx","allow_paid_api":True,
            "target":{"checkpoint_fingerprint":"fixed","api_bases":["http://target"],"max_tokens":100,
                      "max_model_len":200,"model":"m"}, "gold":{},"editor":endpoint,"verifier":endpoint}
        runtime = SimpleNamespace(evaluate_program=AsyncMock(return_value=reliable),aclose=AsyncMock())
        @asynccontextmanager
        async def service(*args,**kwargs): yield
        class HTTP:
            async def __aenter__(self): return self
            async def __aexit__(self,*args): pass
            async def post(self,url,json,**kw):
                j=(json["seed"]-42)//997
                record={"outcome":"CORRECT" if j<4 else "INCORRECT","extracted_answer":"1" if j<4 else "2"}
                return SimpleNamespace(raise_for_status=lambda:None,json=lambda:record)
        relations = {str(i):{"relation":"RELATED_VALID" if i<8 else "DRIFTED"} for i in range(16)}
        with TemporaryDirectory() as tmp:
            config_path = Path(tmp)/"cfg.json"
            config_path.write_text(json.dumps(cfg))
            with patch.object(live,"resolve_config",side_effect=lambda x:x), \
                 patch.object(live.LineageContext,"read",return_value=context), \
                 patch.object(r,"load_pool",return_value=pool), \
                 patch.object(r,"review_relations",AsyncMock(return_value=relations)), \
                 patch.object(live,"SolverConfig"), \
                 patch.object(live,"services",service), \
                 patch.object(live,"RegenerateV3ReliabilityRuntime",return_value=runtime) as factory, \
                 patch.object(live.PairResult,"model_validate",return_value=SimpleNamespace(problem_id="c",normalized_answer="1")), \
                 patch.object(live,"training_text",return_value="solution"), \
                 patch.object(live.httpx,"AsyncClient",side_effect=lambda **kw:HTTP()), \
                 patch.object(live,"classify_rollout",side_effect=lambda payload,*a:payload):
                result=asyncio.run(live.evaluate_live(p,config_path,"DIFFICULTY_POSITIONING",Path(tmp)/"out"))
                self.assertEqual(factory.call_args.args[1].anchored_pool,pool)
                self.assertEqual(result.metrics["combined_score"],.125)
                self.assertEqual(result.metrics["boundary_positioned_yield"],.5)
                pairs=json.loads(next((Path(tmp)/"out").rglob("parent_child_traces.json")).read_text())
                self.assertTrue(all(row["child_kbu"] is None for row in pairs[8:]))


if __name__ == "__main__": unittest.main()
