import json
from pathlib import Path
import tempfile
import unittest
import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent / "openevolve"))

from .v3_gold.behavioral_difficulty import (DifficultyConfig, aggregate, archive_result, candidate_trace,
    classify_rollout, protocol_identity, stage_result)
from .v3_gold.contracts import stable_hash


def payload(answer="1", finish="stop"):
    return {"choices": [{"finish_reason": finish, "message": {"content": "\\boxed{" + answer + "}"}}]}


def trace(correct=4, wrong=4, truncated=0, **kwargs):
    records = [classify_rollout(payload(a, f), "INTEGER", "1") for a, f in
               [("1", "stop")]*correct + [("0", "stop")]*wrong + [("1", "length")]*truncated]
    return candidate_trace(records, gold="1", gold_valid=True, structure_valid=True, **kwargs)


class R6Tests(unittest.TestCase):
    def test_editor_replicas_independent_and_deterministic(self):
        from . import regenerate_v3_runtime as runtime
        class Client:
            def __init__(self, endpoint, trace_dir):
                self.endpoint, self.trace_dir, self.request_count = endpoint, trace_dir, 0
            async def complete(self, messages, seed=None):
                self.request_count += 1
                await asyncio.sleep(0)
                return self.endpoint
            async def aclose(self): pass
        with patch.object(runtime,"AsyncContentChat",Client):
            pool = runtime.EditorReplicaPool(["editor0","editor1"],Path("traces"))
            async def run():
                result = await asyncio.gather(*(pool.complete([],seed=i) for i in range(16)))
                await pool.aclose()
                return result
            self.assertEqual(asyncio.run(run()), ["editor0","editor1"]*8)
            self.assertEqual([c.request_count for c in pool.clients],[8,8])
            self.assertNotEqual(pool.clients[0].trace_dir,pool.clients[1].trace_dir)

    def test_two_editor_launch_commands(self):
        from .v3_gold.r6_services import launch_specs
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/"config.json").write_text('{}')
            cfg = {"editor":{"api_bases":["http://127.0.0.1:8002/v1","http://127.0.0.1:8003/v1"],"model":"editor"},
                   "managed_services":{"enabled":True,"editor":{"model_path":tmp,"gpu_groups":[[0,1],[2,3]],"max_model_len":32768}}}
            specs = launch_specs(cfg,"editor",Path(tmp))
            self.assertEqual(len(specs),2)
            for _,_,cmd,_ in specs:
                self.assertEqual(cmd[cmd.index("--tensor-parallel-size")+1],"2")
            cfg["managed_services"]["editor"]["gpu_groups"] = [[0,1],[1,2]]
            with self.assertRaises(ValueError): launch_specs(cfg,"editor",Path(tmp))

    def test_managed_services_cleanup_on_failure(self):
        from .v3_gold import r6_services as service
        from unittest.mock import MagicMock
        import httpx
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs = [(f"http://127.0.0.1:{8002+i}/v1",[i], ["mock-vllm"],root/f"{i}.log") for i in range(2)]
            processes = [MagicMock(pid=123+i) for i in range(2)]
            for p in processes: p.poll.return_value = None
            fake_os = SimpleNamespace(name="posix",environ={},killpg=MagicMock())
            real_client = httpx.AsyncClient
            async def run():
                async with service.services({"managed_services":{},"editor":{"model":"editor"}},"editor",root):
                    raise RuntimeError("evaluation failed")
            with patch.object(service,"launch_specs",return_value=specs), patch.object(service,"os",fake_os), \
                 patch.object(service,"signal",SimpleNamespace(SIGTERM=15,SIGKILL=9)), \
                 patch.object(service,"socket",SimpleNamespace(socket=MagicMock(return_value=MagicMock()))), \
                 patch.object(service.subprocess,"Popen",side_effect=processes), \
                 patch.object(service.httpx,"AsyncClient",side_effect=lambda **kw: real_client(transport=httpx.MockTransport(
                     lambda request: httpx.Response(200,json={"data":[{"id":"editor"}]})),**kw)):
                with self.assertRaisesRegex(RuntimeError,"evaluation failed"): asyncio.run(run())
            self.assertEqual(fake_os.killpg.call_count,4)
            self.assertEqual(service.OWNED_PROCESSES,[])

    def test_auto_checkpoint_identity_and_change_detection(self):
        from .v3_gold.r6_config import resolve_config
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text('{}', encoding="utf-8")
            weight = root / "model.safetensors"
            weight.write_bytes(b"fake-test-weight")
            source = {"target":{"checkpoint_path":str(root), "checkpoint_fingerprint":"REPLACE_WITH_CURRENT_CHECKPOINT_FINGERPRINT",
                                "api_bases":["http://target"], "max_tokens":6144, "max_model_len":7600}}
            resolved = resolve_config(source)
            self.assertTrue(resolved["target"]["checkpoint_fingerprint"].startswith("local_checkpoint_metadata_v1:"))
            self.assertEqual(resolve_config(resolved), resolved)
            self.assertEqual(source["target"]["checkpoint_fingerprint"], "REPLACE_WITH_CURRENT_CHECKPOINT_FINGERPRINT")
            weight.write_bytes(b"different-test-weight")
            with self.assertRaisesRegex(ValueError,"changed after preflight"):
                resolve_config(resolved)
            self.assertNotEqual(resolve_config(source)["target"]["checkpoint_fingerprint"],resolved["target"]["checkpoint_fingerprint"])

    def test_auto_checkpoint_env_fallback_and_missing_shard(self):
        from .v3_gold.r6_config import resolve_config
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {"target":{"api_bases":["http://target"],"max_tokens":6144,"max_model_len":7600}}
            with patch.dict("os.environ", {"TARGET_MODEL_DIR":tmp}):
                with self.assertRaisesRegex(ValueError,"No config.json"):
                    resolve_config(config)
                (root / "config.json").write_text('{}',encoding="utf-8")
                (root / "model.safetensors").write_bytes(b"fake")
                self.assertEqual(resolve_config(config)["target"]["checkpoint_path"],str(root.resolve()))
                (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map":{"x":"missing.safetensors"}}),encoding="utf-8")
                with self.assertRaisesRegex(ValueError,"Missing checkpoint shard"):
                    resolve_config(config)

    def test_broad_endpoints_and_extremes(self):
        for n, region, eligible in [(0,"TOO_HARD",False),(1,"NEAR_HARD",True),(2,"PREFERRED",True),
                                   (6,"PREFERRED",True),(7,"NEAR_EASY",True),(8,"TOO_EASY",False)]:
            t = trace(n,8-n)
            self.assertEqual((t["region"],t["eligible_for_formal_kbu"]),(region,eligible))

    def test_six_correct_two_truncated_is_easy(self):
        t = trace(6,0,2)
        self.assertEqual(t["solve_rate_given_complete"],1.)
        self.assertEqual(t["region"],"TOO_EASY")
        self.assertEqual(t["completion_rate"],.75)
        self.assertEqual(t["kbu_debug"]["answer_classes"],{"1":6})

    def test_conditional_continuous_edges(self):
        self.assertEqual(trace(5,1,2)["region"], "NEAR_EASY")
        self.assertEqual(trace(1,5,2)["region"], "NEAR_HARD")
        self.assertEqual(trace(6,1,1)["region"], "NEAR_EASY")

    def test_insufficient_completion(self):
        for c in (0,4,5):
            t = trace(c,0,8-c)
            self.assertIsNone(t["solve_rate_given_complete"])
            self.assertEqual(t["region"],"COMPLETION_UNRESOLVED")
            self.assertFalse(t["eligible_for_formal_kbu"])

    def test_truncation_dominates_visible_answer(self):
        self.assertEqual(classify_rollout(payload("1","length"),"INTEGER","1")["outcome"],"TRUNCATED")

    def test_protocol_failure_not_wrong(self):
        for p in ({},payload("not-a-number"),payload("1","content_filter")):
            self.assertEqual(classify_rollout(p,"INTEGER","1")["outcome"],"PROTOCOL_FAILED")

    def test_unresolved_judgment_dominates(self):
        rows = [classify_rollout(payload(),"INTEGER","unsupported-gold")]*8
        t = candidate_trace(rows,gold="unsupported-gold",gold_valid=False,structure_valid=True)
        self.assertEqual(t["region"],"JUDGMENT_UNRESOLVED")
        self.assertIsNone(t["behavioral_difficulty"])

    def test_requested_structure_gate(self):
        t = trace()
        result = candidate_trace(t["records"],gold="1",gold_valid=True,structure_valid=False)
        self.assertFalse(result["eligible_for_formal_kbu"])

    def test_attempted_denominator_and_missing(self):
        s = aggregate([trace()]*4,16)
        self.assertEqual(s["moderate_difficulty_yield"],.25)
        self.assertEqual(s["unassessed_count"],12)
        self.assertEqual(s["region_rates_attempted"]["PREFERRED"],.25)

    def test_no_nll_dependency(self):
        t = trace()
        before = aggregate([t],16)
        t["teacher_solution_mean_nll"] = 9999.
        self.assertEqual(aggregate([t],16),before)

    def test_stage_promotion_and_preservation(self):
        reliability = {"evaluation_status":"COMPLETE","structure_yield":.25,"combined_score":.123456789}
        s = aggregate([trace()]*4,16)
        self.assertEqual(stage_result("RELIABILITY",s,reliability)["metrics"],reliability)
        self.assertTrue(stage_result("DIFFICULTY_POSITIONING",s,reliability)["next_phase_allowed"])
        self.assertFalse(stage_result("DIFFICULTY_POSITIONING",s,{})["next_phase_allowed"])
        with self.assertRaises(ValueError):
            stage_result("UTILITY",aggregate([trace(8,0)],16),reliability,utility_metrics={})

    def test_archives_separate_phase_and_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = aggregate([trace()],1)
            r = {"evaluation_status":"COMPLETE","structure_yield":1.,"combined_score":.3}
            paths = [archive_result(Path(tmp),"program",cfg,stage_result(phase,s,r))
                     for phase in ("RELIABILITY","DIFFICULTY_POSITIONING") for cfg in ("cfg1","cfg2")]
            self.assertEqual(len(set(paths)),4)
            self.assertTrue(all(p.exists() for p in paths))

    def test_budget_changes_protocol(self):
        self.assertNotEqual(stable_hash(protocol_identity({"max_tokens":8192})),
                            stable_hash(protocol_identity({"max_tokens":6144})))

    def test_batch_and_config_validation(self):
        with self.assertRaises(ValueError): trace(3,3)
        with self.assertRaises(ValueError): DifficultyConfig(broad_high=1.1)

    def test_live_pipeline_and_resume_no_target_recalls(self):
        import httpx
        from .v3_gold import r6_runtime
        from .test_v3_gold import _raw, _proposal_dict
        from .v3_gold.consensus import establish_consensus
        pair = establish_consensus(_raw("A"),_raw("B"),"RATIONAL")
        reliable = {"metrics":{"evaluation_status":"COMPLETE","structure_yield":1.,"combined_score":1.},
            "proposals":[{"slot_id":"slot0","proposal":_proposal_dict()}],
            "results":[{"slot_id":"slot0","gold_pass":True,"structure_pass":True,"pair":pair.model_dump(mode="json")}]}
        class Runtime:
            def __init__(self,*args,**kwargs): pass
            async def evaluate_program(self,program): return reliable
            async def aclose(self): pass
        context = SimpleNamespace(model_dump=lambda **kwargs: {})
        program = SimpleNamespace(fingerprint="test-program",output=SimpleNamespace(attempted_candidates=1))
        count = []
        def respond(request):
            count.append(request)
            return httpx.Response(200,json=payload("1/2" if len(count)%2 else "0"))
        real_client = httpx.AsyncClient
        config = {"allow_paid_api":True,"context_path":"mock","editor":{"api_base":"http://editor","model":"editor"},
                  "verifier":{"api_base":"http://verifier","model":"verifier"},"gold":{},
                  "target":{"api_bases":["http://target/v1"],"model":"target","checkpoint_fingerprint":"frozen",
                            "max_tokens":6144,"max_model_len":7600}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "config.json"
            path.write_text(json.dumps(config),encoding="utf-8")
            with patch.object(r6_runtime.LineageContext,"read",return_value=context), \
                 patch.object(r6_runtime,"RegenerateV3ReliabilityRuntime",Runtime), \
                 patch.object(r6_runtime.httpx,"AsyncClient",side_effect=lambda **kw: real_client(transport=httpx.MockTransport(respond),**kw)):
                for _ in range(2):
                    result = asyncio.run(r6_runtime.evaluate_live(program,path,"DIFFICULTY_POSITIONING",root))
                    self.assertEqual(result.metrics["combined_score"],1.)
                    self.assertIn("behavioral_difficulty",result.artifacts)
            self.assertEqual(len(count),8)
            self.assertEqual(len(list(root.glob("difficulty_archive/*/*.json"))),1)


if __name__ == "__main__": unittest.main()
