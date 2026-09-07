import unittest
from .test_r61_optimizer import parent, patch_row
from .v3_gold.r61_optimizer import ProgramPatch, apply_patch, check_cycle
from .v3_gold.r62_pair_feedback import editor_pool, effective_slot_program, preferred_retention


class GuardTests(unittest.TestCase):
    def test_cycle_requires_real_metric_advantage(self):
        p=parent();patch=ProgramPatch.model_validate(patch_row());child=apply_patch(p,patch)
        trace={'recent_programs':[{'round':0,'program':child.fingerprint,'metrics':{'preferred_yield':.125}},
                                 {'round':1,'program':p.fingerprint,'metrics':{'preferred_yield':.25}}]}
        with self.assertRaisesRegex(ValueError,'REQUIRES_MEASURED'):check_cycle(child,patch,trace)
        raw=patch_row();raw['return_evidence']={'round':0,'metric':'preferred_yield','rationale':'Prior observed preferred yield was better.'}
        cited=ProgramPatch.model_validate(raw)
        with self.assertRaisesRegex(ValueError,'NOT_SUPPORTED'):check_cycle(child,cited,trace)
        trace['recent_programs'][0]['metrics']['preferred_yield']=.5
        self.assertEqual(check_cycle(child,cited,trace)['status'],'EVIDENCE_SUPPORTED_RETURN')
        self.assertEqual(check_cycle(child,patch,{'recent_programs':[]})['status'],'NEW_PROGRAM')

    def test_protected_effective_rule_survives_next_global_mutation(self):
        p=parent();child=apply_patch(p,ProgramPatch.model_validate(patch_row()))
        pool={'parents':[{'parent_id':'p'}],'children_per_parent':1}
        row={'parent_id':'p','child_correct':4,'child_completed':8,'child_attempted':8,'child_region':'PREFERRED',
             'truncated':0,'protocol_failed':0,'relation':'TOO_CLOSE','overshot_to_easy':False,
             'recommended_action':'PRESERVE_DIFFICULTY','exact_duplicate':False}
        feedback={'per_slot_feedback':[row]};reliable={'proposals':[{'proposal':{'problem':'previous'}}]}
        first=editor_pool(pool,feedback,reliable,p)
        self.assertEqual(effective_slot_program(child,first['parents'][0]).fingerprint,p.fingerprint)
        second=editor_pool(pool,feedback,reliable,child,first)
        self.assertEqual(effective_slot_program(child,second['parents'][0]).fingerprint,p.fingerprint)
        row['child_region']='TOO_HARD'
        released=editor_pool(pool,feedback,reliable,child,first)
        self.assertEqual(effective_slot_program(child,released['parents'][0]).fingerprint,child.fingerprint)

    def test_retention_separates_regression_from_missing_evidence(self):
        rows=[{'parent_id':str(i),'child_region':'PREFERRED','relation':'RELATED_VALID','exact_duplicate':False} for i in range(3)]
        pairs=[{'parent_id':'0','reward_eligible':True,'child_region':'PREFERRED','child_solve_rate':.5},
               {'parent_id':'1','reward_eligible':True,'child_region':'TOO_EASY','child_solve_rate':1.},
               {'parent_id':'2','reward_eligible':False,'child_region':None}]
        r=preferred_retention({'per_slot_feedback':rows},pairs)
        self.assertEqual(r['retention_rate'],1/3);self.assertEqual(r['regression_rate'],1/3)
        self.assertEqual(r['unresolved_or_invalid_count'],1)


if __name__=='__main__':unittest.main()
