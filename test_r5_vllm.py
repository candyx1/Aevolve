import math
from types import SimpleNamespace
import unittest
import tempfile
import json
from pathlib import Path
from unittest.mock import patch

from .v3_gold.vllm_nll_worker import response_nll
from .v3_gold.r5_vllm_pool import partition_rows
from .v3_gold.supervised_tokens import supervision_tokens


class VllmNllTests(unittest.TestCase):
    def test_launcher_starts_four_isolated_processes_and_merges(self):
        from .v3_gold.r5_vllm_pool import main
        from .v3_gold.contracts import stable_hash
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); parent=root/"parent"; parent.mkdir(); output=root/"output"; output.mkdir()
            (parent/"final_result.json").write_text(json.dumps({"results":[{"problem":str(i),"training_output":"a"} for i in range(8)]}))
            (output/"calibration_labels.json").write_text("[]")
            devices=[]
            def launch(command, **kwargs):
                devices.append(kwargs["env"]["CUDA_VISIBLE_DEVICES"])
                self.assertTrue(kwargs["start_new_session"])
                job=json.loads(Path(command[-1]).read_text())
                Path(job["result"]).write_text(json.dumps({"worker":{"fingerprint":"same"},
                    "results":{stable_hash(row):{"raw_gold_mean_nll":.2} for row in job["rows"]}}))
                return SimpleNamespace(poll=lambda:0, returncode=0)
            argv=["pool", "--parent",str(parent),"--output",str(output),"--cache",str(root/"cache"),"--model",str(root/"model")]
            with patch("sys.argv",argv), patch("Aevolve.v3_gold.r5_vllm_pool.subprocess.Popen",side_effect=launch), patch("Aevolve.v3_gold.r5_vllm_pool.stop_services"), patch("Aevolve.v3_gold.r5_vllm_pool.signal.signal"):
                main()
            self.assertEqual(devices,["0","1","2","3"])
            self.assertEqual(len(json.loads((output/"vllm_nll_results.json").read_text())["results"]),8)

    def test_response_mask_excludes_prompt_and_first_token(self):
        ids = [8, 9, 10, 11]
        probs = [None, {9: SimpleNamespace(logprob=-100)},
                 {10: SimpleNamespace(logprob=-.2)}, {11: SimpleNamespace(logprob=-.4)}]
        result = response_nll(ids, 2, probs)
        self.assertAlmostEqual(result["raw_gold_mean_nll"], .3)
        self.assertEqual(result["supervised_token_count"], 2)
        with self.assertRaisesRegex(ValueError, "missing_actual"):
            response_nll(ids, 2, [None, {}, {}, {}])

    def test_invalid_logprobs_never_fabricated(self):
        for value in [float("nan"), float("inf"), .1]:
            with self.assertRaises(ValueError):
                response_nll([0,1], 1, [None, {1:SimpleNamespace(logprob=value)}])
        with self.assertRaises(ValueError): response_nll([0,1], 1, None)

    def test_four_shards_balanced_disjoint_and_deduplicated(self):
        rows = [{"input": str(i), "output": "solution"} for i in range(225)]
        shards = partition_rows(rows+rows[:2])
        self.assertEqual([len(s) for s in shards], [57,56,56,56])
        self.assertEqual(len({r["input"] for s in shards for r in s}),225)

    def test_shared_builder_strict_and_legacy_equivalence(self):
        class Tokenizer:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return "user-prefix" if add_generation_prompt else "user-prefix solution"
            def __call__(self, text, add_special_tokens):
                return SimpleNamespace(input_ids=list(range(len(text))))
        tok=Tokenizer()
        ids, prefix=supervision_tokens(tok, {"input":"q","output":"a"}, 40)
        self.assertEqual(ids, list(range(len("user-prefix solution"))))
        self.assertEqual(prefix,len("user-prefix"))
        with self.assertRaisesRegex(ValueError,"supervision_too_long"):
            supervision_tokens(tok,{"input":"q","output":"a"}, 5)
        ids,prefix=supervision_tokens(tok,{"input":"q","output":"a"},5,False)
        self.assertEqual((len(ids),prefix),(5,5))


if __name__ == "__main__": unittest.main()
