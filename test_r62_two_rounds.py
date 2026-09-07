import asyncio
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch, AsyncMock
from .v3_gold import r62_two_rounds as m
from .v3_gold.r62_pair_feedback import build_feedback, editor_pool
from .v3_gold.r62_anchored import anchored_prompt, pair_traces
from .v3_gold.behavioral_difficulty import aggregate
from .test_r62_anchored import parent, measured
from .test_r61_optimizer import parent as program_fixture


def fixture(pool, rates):
    reliable={'proposals':[{'slot_id':str(i),'proposal':{'problem':f'child {i}'}} for i in range(8)]}
    cs=[{'slot_id':str(i),'sample_id':f'c{i}','problem':f'child {i}','gold_answer':'1','answer_type':'INTEGER',
         **measured(p)} for i,p in enumerate(rates)]
    pairs=pair_traces(reliable,pool,{str(i):{'relation':'RELATED_VALID'} for i in range(8)},cs,cs)
    return reliable,cs,pairs,aggregate(cs,8)


class TwoRoundsTests(unittest.TestCase):
    def test_feedback_allowlist_and_different_actions(self):
        pool={'parents':[parent(0.,str(i)) for i in range(8)],'children_per_parent':1}
        reliable,cs,pairs,summary=fixture(pool,[0.,.125,.5,1.,0.,0.,0.,0.])
        feedback=build_feedback(pool,reliable,cs,pairs,summary,{'block':'reasoning'})
        self.assertEqual([r['recommended_action'] for r in feedback['per_slot_feedback'][:4]],
                         ['EASE_ONE_STEP','EASE_SLIGHTLY','PRESERVE_DIFFICULTY','HARDEN_ONE_STEP'])
        selected=editor_pool(pool,feedback)['parents'][2]
        selected['editor_feedback']['gold_answer']='SECRET_ANSWER'
        selected['editor_feedback']['records']='SECRET_REASONING'
        prompt=anchored_prompt('base',selected)
        self.assertIn('PRESERVE_DIFFICULTY',prompt)
        self.assertNotIn('SECRET',prompt)
        self.assertNotIn('gold_answer',json.dumps(feedback))

    def test_two_sequential_mutations_receive_previous_round_feedback(self):
        pool={'parents':[parent(0.,str(i)) for i in range(8)],'children_per_parent':1}
        pool['parent_pool_hash']=m.stable_hash(pool)
        initial=json.loads(program_fixture().model_dump_json());initial['output']['attempted_candidates']=8
        cfg={'target':{'model':'llama-3.1-8b-instruct','checkpoint_fingerprint':'fixed'},
             'managed_services':{'target':{'gpu_groups':[[0],[1],[2],[3]]}},
             'context_path':'ctx','allow_paid_api':True,'optimizer':{}}
        original={'baseline_manifest':{'sampling':{'sampling_config':{'checkpoint_fingerprint':'fixed',
                   'seed':42,'instruction':'fixed prompt'}},'deployment':cfg['managed_services']},'config':cfg}
        baseline=fixture(pool,[0.]*8);baseline[0]['program']=initial
        seen=[]
        async def optimizer(program,feedback,*args):
            seen.append((program.fingerprint,feedback))
            child=json.loads(program.model_dump_json())
            child['reasoning']['depth_band']='low' if len(seen)==1 else 'high'
            return {'evaluation_status':'COMPLETE','child':child,'patch':{'block':'reasoning','new_value':child['reasoning']}}
        async def measure(program,cfg,context,actual_pool,instruction,work):
            self.assertEqual(instruction,'fixed prompt')
            n=len(seen)
            self.assertEqual(actual_pool['parents'][0]['editor_feedback']['child_correct'],0 if n==1 else 4)
            return fixture(pool,[.5]*4+[0.]*4 if n==1 else [.5]*8)
        with TemporaryDirectory() as tmp:
            tmp=Path(tmp);source=tmp/'source';out=tmp/'out';config=tmp/'cfg.json'
            config.write_text('{}')
            for name,value in [('parent_child_traces.json',[]),('manifest.json',original),('parent_pool.json',pool),('mutation.json',{'patch':{'block':'synthesis'}})]:
                m.atomic_json(source/name,value)
            args=SimpleNamespace(source=source,output=out,config=config,audit=False)
            with patch.object(m,'prepare',return_value=cfg),patch.object(m,'configure',return_value=cfg), \
                 patch.object(m,'resolve_config',return_value=cfg),patch.object(m.LineageContext,'read',return_value=SimpleNamespace(model_dump=lambda **kw:{})), \
                 patch.object(m,'load_measurement',return_value=baseline),patch.object(m,'optimize',side_effect=optimizer),patch.object(m,'measure',side_effect=measure):
                result=asyncio.run(m.run(args))
            self.assertEqual(len(seen),2)
            self.assertNotEqual(seen[0][0],seen[1][0])
            self.assertEqual(seen[1][1]['per_slot_feedback'][0]['child_correct'],4)
            self.assertEqual(seen[1][1]['previous_patch']['block'],'reasoning')
            self.assertTrue(result['consecutive_strict_improvement'])
            self.assertEqual([h['metrics']['qualified_moderate_yield'] for h in result['history']],[0.,.5,1.])

    def test_worsening_is_reported_not_hidden(self):
        history=[{'metrics':{'qualified_moderate_yield':x}} for x in (.25,.5,.125)]
        r=m.progress_result(history)
        self.assertFalse(r['consecutive_strict_improvement'])
        self.assertFalse(r['consecutive_non_decrease'])


if __name__=='__main__':unittest.main()
