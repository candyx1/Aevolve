import unittest
from .v3_gold.r62_anchored import pair_traces, summarize_pairs
from .test_r62_anchored import parent, measured


class CloseAllowedTests(unittest.TestCase):
    def test_close_credit_duplicates_and_drift(self):
        p=parent(0.);pool={'parents':[p],'children_per_parent':4}
        texts=['new instance','new instance',p['problem'],'different']
        reliable={'proposals':[{'slot_id':str(i),'proposal':{'problem':s}} for i,s in enumerate(texts)]}
        relations={str(i):{'relation':'TOO_CLOSE' if i<3 else 'DRIFTED'} for i in range(4)}
        candidates=[{'slot_id':str(i),'sample_id':str(i)} for i in range(4)]
        pairs=pair_traces(reliable,pool,relations,candidates,[measured(.5) for _ in range(4)])
        self.assertEqual([r['reward_eligible'] for r in pairs],[True,False,False,False])
        s=summarize_pairs(pairs,4)
        self.assertEqual(s['boundary_positioned_yield'],.25)
        self.assertEqual(s['relation_rates_attempted']['TOO_CLOSE'],.75)
        self.assertEqual(s['exact_duplicate_count'],2)


if __name__=='__main__':unittest.main()
