import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock
from .v3_gold.r62_static_utility import run
from .v3_gold.r62_probe12 import build, PROBE_IDS, TEST_IDS, DEFERRED_IDS
from .v3_gold.r62_static_utility import validate_worker, validate_gradient


class StaticSafetyTests(unittest.TestCase):
    def test_test_environment_disables_broken_compile_cache(self):
        import os
        from .v3_gold.r62_static_test import configure_test_environment
        with patch.dict(os.environ,{},clear=True):
            configure_test_environment('/model')
            self.assertEqual(os.environ['VLLM_DISABLE_COMPILE_CACHE'],'1')
            self.assertEqual(os.environ['R62_TARGET_PROFILE'],'llama8b')
            self.assertEqual(os.environ['TARGET_MODEL_DIR'],'/model')
        with patch.dict(os.environ,{'VLLM_DISABLE_COMPILE_CACHE':'0'},clear=True):
            configure_test_environment('/model')
            self.assertEqual(os.environ['VLLM_DISABLE_COMPILE_CACHE'],'0')

    def test_probe_split_and_exact_references(self):
        dataset=Path(__file__).parent.parent/'EvalTree/Datasets/SyntheticMath400/dataset.jsonl'
        if not dataset.is_file():
            self.skipTest('External SyntheticMath400 dataset is not distributed')
        split=build(dataset)
        self.assertEqual(len(split['probe']),12)
        self.assertEqual(len(split['test']),4)
        self.assertFalse(set(PROBE_IDS)&set(TEST_IDS))
        self.assertFalse(set(PROBE_IDS+TEST_IDS)&set(DEFERRED_IDS+[25]))
        self.assertTrue(all(p['checker'] and len(p['output'])>100 for p in split['probe']))

    def test_four_disjoint_test_replicas(self):
        from .v3_gold.r62_target_retest import configure
        with patch.dict('os.environ',{'R62_TARGET_PROFILE':'llama8b','TARGET_MAX_NUM_SEQS':'32'}):
            cfg=configure({'target':{}})
        self.assertEqual(cfg['managed_services']['target']['gpu_groups'],[[0],[1],[2],[3]])
        self.assertEqual(len(cfg['target']['api_bases']),4)
        self.assertEqual(cfg['managed_services']['target']['max_num_seqs'],32)

    def test_checkpoint_and_mode(self):
        manifest = {'sampling': {'sampling_config': {'checkpoint_fingerprint': 'llama'}}}
        worker = {'checkpoint_fingerprint': 'llama', 'strict_gradient': True,
                  'gradient_mode': 'eval_dropout_disabled_no_optimizer_step'}
        validate_worker(worker, manifest)
        for change in ({'checkpoint_fingerprint': 'qwen'}, {'strict_gradient': False}, {'gradient_mode': 'train'}):
            with self.assertRaises(ValueError):
                validate_worker({**worker, **change}, manifest)

    def test_invalid_gradients_rejected(self):
        worker = {'fingerprint': 'worker'}
        value = {'worker_fingerprint': 'worker', 'gradient_alignment': .3,
                 'gradient_norm': 1., 'target_gradient_norm': 2., 'gradient_inner_product': .6}
        validate_gradient(value, worker)
        for change in ({'gradient_alignment': float('nan')}, {'gradient_norm': 0},
                       {'worker_fingerprint': 'other'}, {'gradient_alignment': 1.1}):
            with self.assertRaises(ValueError):
                validate_gradient({**value, **change}, worker)

    def test_resume_only_uses_gradient_endpoint(self):
        manifest = {'sampling': {'sampling_config': {'checkpoint_fingerprint': 'llama'}},
                    'probe': [{'input': 'probe', 'output': 'reference'}],
                    'candidates': [{'round': 1, 'problem': 'candidate', 'training_output': 'gold',
                                    'behavior': {'region': 'PREFERRED'}}]}
        worker = {'checkpoint_fingerprint': 'llama', 'strict_gradient': True, 'fingerprint': 'w',
                  'gradient_mode': 'eval_dropout_disabled_no_optimizer_step'}
        value = {'worker_fingerprint': 'w', 'gradient_alignment': .3, 'gradient_norm': 1.,
                 'target_gradient_norm': 2., 'gradient_inner_product': .6}
        http = MagicMock()
        http.get.return_value.json.return_value = worker
        http.post.return_value.json.return_value = value
        with tempfile.TemporaryDirectory() as directory, \
                patch('Aevolve.v3_gold.r62_static_utility.collect', return_value=manifest), \
                patch('Aevolve.v3_gold.r62_static_utility.httpx.Client') as client:
            client.return_value.__enter__.return_value = http
            args = SimpleNamespace(source=Path(directory), output=Path(directory)/'output',
                                   context=None, dataset=None, model=None, audit=False, timeout=1, api_base='http://local/v1')
            self.assertEqual(run(args)['new_gradient_calls'], 1)
            self.assertEqual(run(args)['new_gradient_calls'], 0)
            self.assertEqual(http.post.call_count, 1)
            self.assertEqual(http.post.call_args.args[0], 'http://local/v1/gradient')


if __name__ == '__main__':
    unittest.main()
