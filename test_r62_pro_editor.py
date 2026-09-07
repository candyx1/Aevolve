import asyncio
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from .regenerate_v3_runtime import AsyncContentChat, ChatEndpoint, V3ProtocolFailure
from .v3_gold.r62_pro_editor import prepare
from .v3_gold.r6_services import launch_specs


class ProEditorTests(unittest.TestCase):
    def test_remote_editor_does_not_launch_vllm_or_change_target(self):
        cfg={"editor":{"model":"old","api_bases":["http://old"]},
             "target":{"model":"qwen","max_model_len":7600,"api_bases":["http://a"]},
             "gold":{"model":"gold"},"verifier":{"model":"v"},"optimizer":{"model":"o"}}
        resolved=prepare(cfg)
        for role in ("target","gold","verifier","optimizer"):
            self.assertEqual(resolved[role],cfg[role])
        self.assertNotIn("api_bases",resolved["editor"])
        self.assertEqual(launch_specs(resolved,"editor",Path("unused")),[])
        self.assertEqual(cfg["editor"]["model"],"old")

    def test_payload_and_public_content_only(self):
        async def exercise():
            for thinking in (True,False):
                requests=[]
                def handler(request):
                    body=json.loads(request.content);requests.append(body)
                    return httpx.Response(200,json={"choices":[{"finish_reason":"stop","message":{
                        "content":'{"public":true}',"reasoning_content":"PRIVATE_INVALID_JSON"}}]})
                async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
                    chat=AsyncContentChat(ChatEndpoint("https://api.deepseek.com/v1","deepseek-v4-pro","dummy",
                        thinking=thinking,provider="deepseek"),http_client=http)
                    self.assertEqual(await chat.complete([{"role":"user","content":"JSON"}],seed=12),'{"public":true}')
                    body=requests[0]
                    self.assertEqual(body["response_format"],{"type":"json_object"})
                    self.assertEqual(body["thinking"]["type"],"enabled" if thinking else "disabled")
                    self.assertNotIn("seed",body)
                    self.assertEqual("temperature" in body,not thinking)
        asyncio.run(exercise())

    def test_empty_or_truncated_content_not_recovered_from_reasoning(self):
        async def exercise():
            for finish,content in (("length",'{"valid":true}'),("stop","")):
                def handler(request):
                    return httpx.Response(200,json={"choices":[{"finish_reason":finish,"message":{
                        "content":content,"reasoning_content":'{"valid":true}'}}]})
                async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
                    chat=AsyncContentChat(ChatEndpoint("https://api.deepseek.com/v1","deepseek-v4-pro","dummy",
                        thinking=True,provider="deepseek"),http_client=http)
                    with self.assertRaises(V3ProtocolFailure):
                        await chat.complete([{"role":"user","content":"JSON"}])
        asyncio.run(exercise())


if __name__ == "__main__": unittest.main()
