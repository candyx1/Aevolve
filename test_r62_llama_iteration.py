import asyncio
import json
import unittest
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch, AsyncMock
from .v3_gold import r62_llama_iteration as m


class IterationTests(unittest.TestCase):
    def test_dependency_fix_reuses_only_matching_completed_work(self):
        pool={'parents':[{'dependency':'A_TO_B','parent_id':'p'}],'children_per_parent':1}
        pool['parent_pool_hash']=m.stable_hash(pool)
        identity={'pool':pool,'code':'new','config':{'target':'same'}}
        legacy=copy.deepcopy(identity)
        legacy['code']='5ca6d57155f8368373b9bcb015a7cd76ccf01dbb833dd309df0ded789ec30216'
        legacy['pool']['parents'][0].pop('dependency')
        legacy['pool']['parent_pool_hash']=m.stable_hash({k:v for k,v in legacy['pool'].items() if k!='parent_pool_hash'})
        with TemporaryDirectory() as tmp:
            output=Path(tmp);previous=output/'old';work=output/'new'
            m.atomic_json(previous/'manifest.json',legacy)
            m.atomic_json(previous/'mutation.json',{'evaluation_status':'COMPLETE','child':{'x':1}})
            m.atomic_json(previous/'completed_reliability.json',{'metrics':{'evaluation_status':'COMPLETE'},'program':{'x':1}})
            changed=copy.deepcopy(identity);changed['config']['target']='different'
            m.resume_dependency_fix(output,work,changed)
            self.assertFalse((work/'mutation.json').exists())
            m.resume_dependency_fix(output,work,identity)
            self.assertTrue((work/'resume_provenance.json').exists())
            self.assertEqual(m.read(work/'completed_reliability.json'),m.read(previous/'completed_reliability.json'))

    def test_synced_baseline_audit_and_mutation_failure_stop(self):
        source=Path(__file__).parent/'artifacts/r62_target_llama8b_4replicas'
        if not (source/'result.json').exists():self.skipTest('Synced experimental fixture not present')
        folder=source/Path(m.read(source/'result.json')['work_dir']).name
        bm=m.read(folder/'manifest.json')
        cfg={'target':bm['sampling']['sampling_config'], 'managed_services':bm['deployment'],
             'context_path':'unused','optimizer':{},'allow_paid_api':True}
        with TemporaryDirectory() as tmp:
            tmp=Path(tmp);config=tmp/'config.json';config.write_text('{}')
            args=SimpleNamespace(source=source,output=tmp/'out',config=config,audit=True)
            optimizer=AsyncMock(return_value={'evaluation_status':'MUTATION_FAILED'})
            with patch.object(m,'prepare',return_value=cfg),patch.object(m,'configure',return_value=cfg), \
                 patch.object(m,'resolve_config',return_value=cfg),patch.object(m.LineageContext,'read'), \
                 patch.object(m,'optimize',optimizer),patch.object(m,'RegenerateV3ReliabilityRuntime') as runtime:
                result=asyncio.run(m.run(args))
                self.assertEqual(result['new_api_calls'],0);optimizer.assert_not_called()
                pool=m.read(Path(result['work_dir'])/'parent_pool.json')
                self.assertEqual(len(pool['parents']),8)
                self.assertTrue(all(p['dependency'] in {'A_TO_B','B_TO_A','JOINT'} for p in pool['parents']))
                self.assertTrue(all(p['behavior']=='TOO_HARD' for p in pool['parents']))
                args.audit=False
                result=asyncio.run(m.run(args))
                self.assertEqual(result['evaluation_status'],'MUTATION_FAILED')
                optimizer.assert_awaited_once();runtime.assert_not_called()


if __name__=='__main__':unittest.main()
