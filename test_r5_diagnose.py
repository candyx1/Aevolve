import unittest
from types import SimpleNamespace

from .v3_gold.r5_diagnose import spearman, variants, token_summary
from .v3_gold.vllm_nll_worker import response_nll


class DiagnoseTests(unittest.TestCase):
    def test_ranks_ties_and_constant(self):
        self.assertAlmostEqual(spearman([1,1,3],[3,3,1]),-1.)
        self.assertIsNone(spearman([1,1,1],[1,2,3]))

    def test_token_trace_reconstructs_mean_and_keeps_positions(self):
        tokenizer=SimpleNamespace(decode=lambda ids,skip_special_tokens:str(ids[0]))
        result=response_nll([1,2,3],1,[None,{2:SimpleNamespace(logprob=-1.)},{3:SimpleNamespace(logprob=-3.)}],tokenizer)
        self.assertEqual([t['sequence_index'] for t in result['token_contributions']],[1,2])
        self.assertEqual(token_summary(result)['mean_nll'],2.)
        self.assertEqual(token_summary(result)['top_tokens'][0]['token_id'],3)
        result['raw_gold_mean_nll']=10.
        with self.assertRaises(ValueError): token_summary(result)

    def test_controls_preserve_original_and_isolate_quotes(self):
        original='The event \u201codd\u201d is impossible.\n\nFINAL_ANSWER: \\boxed{0}'
        candidate={'problem':'question','training_output':original}
        rows=variants(candidate)
        self.assertEqual(candidate['training_output'],original)
        self.assertEqual(rows[0]['output'],original)
        self.assertEqual(rows[1]['output'],original.replace('\u201c','"').replace('\u201d','"'))
        self.assertNotIn('FINAL_ANSWER',rows[3]['output'])
        self.assertTrue(all(r['input']=='question' for r in rows))


if __name__=='__main__': unittest.main()
