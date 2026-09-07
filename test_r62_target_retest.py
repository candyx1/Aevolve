import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import httpx
from .v3_gold import r62_target_retest as retest
from .v3_gold.r6_services import launch_specs
from .test_r62_anchored import measured


class RetestTests(unittest.TestCase):
    def test_llama_checkpoint_and_four_replicas(self):
        from .v3_gold.r6_config import resolve_config
        with TemporaryDirectory() as tmp:
            (Path(tmp)/"config.json").write_text('{}')
            (Path(tmp)/"model.safetensors").write_bytes(b'test')
            with patch.dict(retest.os.environ,{"R62_TARGET_PROFILE":"llama8b","TARGET_MODEL_DIR":tmp,"TARGET_MAX_NUM_SEQS":"32"}):
                cfg=resolve_config(retest.configure({"target":{"model":"qwen","checkpoint_path":"old",
                    "checkpoint_fingerprint":"old-qwen"}}))
            self.assertNotEqual(cfg["target"]["checkpoint_fingerprint"],"old-qwen")
            self.assertEqual(cfg["target"]["chat_template_kwargs"],{})
            specs=launch_specs(cfg,"target",Path(tmp))
            self.assertEqual([s[1] for s in specs],[[0],[1],[2],[3]])
            for _,_,cmd,_ in specs:
                self.assertEqual(cmd[cmd.index("--tensor-parallel-size")+1],"1")

    def test_sampler_warmup_override(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp)/"config.json").write_text('{}')
            with patch.dict(retest.os.environ,{"TARGET_MAX_NUM_SEQS":"32"}):
                cfg=retest.configure({"target":{"model":"qwen","checkpoint_path":tmp}})
            for _,_,cmd,_ in launch_specs(cfg,"target",Path(tmp)):
                self.assertEqual(cmd[cmd.index("--max-num-seqs")+1],"32")
                self.assertEqual(cmd[cmd.index("--max-model-len")+1],"16384")
            with patch.dict(retest.os.environ,{"TARGET_MAX_NUM_SEQS":"0"}):
                with self.assertRaises(ValueError): retest.configure({"target":{}})

    def test_two_tp2_services_leave_max_num_seqs_to_vllm(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp)/"config.json").write_text('{}')
            cfg=retest.configure({"target":{"model":"qwen","checkpoint_path":tmp}})
            specs=launch_specs(cfg,"target",Path(tmp))
            self.assertEqual([s[1] for s in specs],[[0,1],[2,3]])
            for _,_,cmd,_ in specs:
                self.assertEqual(cmd[cmd.index("--tensor-parallel-size")+1],"2")
                self.assertEqual(cmd[cmd.index("--max-model-len")+1],"16384")
                self.assertNotIn("--max-num-seqs",cmd)
            self.assertEqual(cfg["target"]["max_tokens"],16352)

    def test_output_budget_bounds(self):
        for count in (1,400,16000,16351):
            budget=retest.output_budget(count)
            self.assertGreater(budget,0)
            self.assertEqual(count+budget,16352)
        for count in (0,-1,16352,17000,None,True,1.5):
            with self.assertRaises(ValueError): retest.output_budget(count)

    def test_fixed_retest_64_requests_and_resume(self):
        self.check_fixed_retest(False)

    def test_llama_requests_and_resume(self):
        with patch.dict(retest.os.environ,{"R62_TARGET_PROFILE":"llama8b"}):
            self.check_fixed_retest(True)

    def check_fixed_retest(self,llama):
        calls=[];token_calls=[]
        ports=[]
        def handler(req):
            body=json.loads(req.content)
            index=int(body["messages"][0]["content"].splitlines()[0].split()[-1])
            count=400+index*10
            if req.url.path=="/tokenize":
                token_calls.append(body)
                self.assertTrue(body["add_generation_prompt"])
                if llama: self.assertNotIn("chat_template_kwargs",body)
                else: self.assertEqual(body["chat_template_kwargs"],{"enable_thinking":True})
                return httpx.Response(200,json={"count":count})
            calls.append(body)
            ports.append(req.url.port)
            if llama:
                self.assertEqual(body["model"],"llama-3.1-8b-instruct")
                self.assertNotIn("chat_template_kwargs",body)
            self.assertEqual(body["max_tokens"],16384-count-32)
            self.assertTrue(body["messages"][0]["content"].endswith(retest.PROMPT))
            return httpx.Response(200,json={"choices":[{"finish_reason":"stop","message":{"content":r"\boxed{1}"}}]})
        actual=httpx.AsyncClient
        @asynccontextmanager
        async def service(*args): yield
        old=[{**measured(1.),"problem":f"problem {i}","sample_id":str(i),"slot_id":str(i),"gold_answer":"1","answer_type":"INTEGER"} for i in range(8)]
        with TemporaryDirectory() as tmp:
            source=Path(tmp)/"source";source.mkdir()
            for name in ("completed_reliability.json","candidate_traces.json"):
                (source/name).write_text('{}')
            (source/"manifest.json").write_text(json.dumps({"live_config":{"target":{"model":"qwen"}}}))
            with patch.object(retest,"load_candidates",return_value=old),patch.object(retest,"resolve_config",side_effect=lambda c:c), \
                 patch.object(retest,"services",service),patch.object(retest.httpx,"AsyncClient",side_effect=lambda **kw:actual(transport=httpx.MockTransport(handler))):
                result=asyncio.run(retest.run(source,Path(tmp)/"out"))
                self.assertEqual(len(calls),64)
                self.assertEqual(len(token_calls),32 if llama else 16)
                self.assertEqual(set(ports),{8005,8006,8007,8008} if llama else {8005,8006})
                self.assertTrue(all(ports.count(p)==(16 if llama else 32) for p in set(ports)))
                self.assertEqual(result["after"]["mean_completion_rate_assessed"],1.)
                self.assertIsNone(result["score"])
                asyncio.run(retest.run(source,Path(tmp)/"out"))
                self.assertEqual(len(calls),64)
                self.assertEqual(len(token_calls),32 if llama else 16)


if __name__=="__main__":unittest.main()
