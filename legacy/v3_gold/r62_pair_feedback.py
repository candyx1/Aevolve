"""Compact, answer-free slot feedback for optimizer and editor."""
from .r62_anchored import summarize_pairs

VERSION = 'R62_SLOT_FEEDBACK_PROTECTED_V2'


def build_feedback(pool, reliable, candidates, pairs, summary, previous_patch):
    by_slot={c['slot_id']:c for c in candidates}
    if len(pairs)!=len(pool['parents']):raise ValueError('Feedback must cover all frozen parents')
    rows=[]
    for index,(parent,pair,proposal) in enumerate(zip(pool['parents'],pairs,reliable['proposals'])):
        if pair['parent_id']!=parent['parent_id'] or pair['slot_id']!=proposal['slot_id']:
            raise ValueError('Feedback parent/slot alignment mismatch')
        trace=by_slot.get(pair['slot_id'],{})
        region=trace.get('region')
        if not trace:action='REPAIR_VALIDITY'
        elif region in {'COMPLETION_UNRESOLVED','JUDGMENT_UNRESOLVED'}:action='REPAIR_COMPLETION_OR_JUDGMENT'
        elif region=='TOO_HARD':action='EASE_ONE_STEP'
        elif region=='NEAR_HARD':action='EASE_SLIGHTLY'
        elif region=='PREFERRED':action='PRESERVE_DIFFICULTY'
        elif region=='NEAR_EASY':action='HARDEN_SLIGHTLY'
        else:action='HARDEN_ONE_STEP'
        if pair['relation'] in {'DRIFTED','UNRESOLVED'} or pair.get('exact_duplicate'):action='REPAIR_LOCALITY_OR_DUPLICATE'
        counts=trace.get('outcome_counts',{})
        rows.append({'slot_index':index,'parent_id':parent['parent_id'],
            'parent_correct':sum(r['outcome']=='CORRECT' for r in parent['records']),
            'parent_completed':sum(r['outcome'] in {'CORRECT','INCORRECT'} for r in parent['records']),
            'child_correct':trace.get('correct_trials'), 'child_completed':trace.get('completed_trials'),
            'child_attempted':trace.get('attempted_trials',0),'child_region':region,
            'truncated':counts.get('TRUNCATED',0),'protocol_failed':counts.get('PROTOCOL_FAILED',0),
            'relation':pair['relation'],'exact_duplicate':pair.get('exact_duplicate',False),
            'boundary_movement':pair['boundary_movement'],
            'overshot_to_easy':parent['solve_rate']<.25 and region in {'TOO_EASY','NEAR_EASY'},
            'recommended_action':action})
    return {**summary,'anchored':summarize_pairs(pairs,len(rows)),
            'pair_feedback_version':VERSION,'previous_patch':previous_patch,'per_slot_feedback':rows,
            'feedback_scope':'Previous candidate counts per frozen slot; one global program patch must address heterogeneous outcomes.'}


def editor_pool(pool, feedback, previous_reliable=None, previous_program=None, previous_pool=None):
    import copy
    from .contracts import stable_hash
    result=copy.deepcopy(pool)
    previous=(previous_reliable or {}).get('proposals',[])
    for index,(parent,row) in enumerate(zip(result['parents'],feedback['per_slot_feedback'])):
        if parent['parent_id']!=row['parent_id']:raise ValueError('Editor feedback parent mismatch')
        parent['editor_feedback']={k:row[k] for k in ('child_correct','child_completed','child_attempted',
            'child_region','truncated','protocol_failed','relation','overshot_to_easy','recommended_action')}
        if previous and row['child_attempted'] and row['relation'] in {'RELATED_VALID','TOO_CLOSE'} and not row['exact_duplicate']:
            parent['previous_candidate_problem']=(previous[index].get('proposal') or {}).get('problem')
            if row['child_region']=='PREFERRED' and previous_program is not None:
                earlier=(previous_pool or pool)['parents'][index]
                parent['protected_program']=earlier.get('protected_program',previous_program.model_dump(mode='json'))
                parent['preferred_protection']='KEEP_EFFECTIVE_RULE_AND_MATHEMATICAL_STRUCTURE'
    result['parent_pool_hash']=stable_hash({k:v for k,v in result.items() if k!='parent_pool_hash'})
    return result


def effective_slot_program(program,parent):
    from ..regenerate_schema import GeneratorProgram
    import json
    if parent.get('protected_program'):
        return GeneratorProgram.model_validate_json(json.dumps(parent['protected_program']))
    return program


def preferred_retention(feedback,pairs):
    protected=[r for r in feedback['per_slot_feedback'] if r['child_region']=='PREFERRED' and
               r['relation'] in {'RELATED_VALID','TOO_CLOSE'} and not r['exact_duplicate']]
    by_parent={p['parent_id']:p for p in pairs}
    outcomes=[]
    for row in protected:
        p=by_parent.get(row['parent_id'],{})
        status=('RETAINED' if p.get('reward_eligible') and p.get('child_region')=='PREFERRED' else
                'REGRESSED' if p.get('reward_eligible') and p.get('child_solve_rate') is not None else 'UNRESOLVED_OR_INVALID')
        outcomes.append({'parent_id':row['parent_id'],'status':status,'new_region':p.get('child_region')})
    n=len(outcomes)
    return {'protected_count':n,'regression_rate':sum(x['status']=='REGRESSED' for x in outcomes)/n if n else None,
            'retention_rate':sum(x['status']=='RETAINED' for x in outcomes)/n if n else None,
            'unresolved_or_invalid_count':sum(x['status']=='UNRESOLVED_OR_INVALID' for x in outcomes),'slots':outcomes}


def comparison_metrics(summary,pairs):
    n=len(pairs)
    return {'qualified_moderate_yield':sum(p['reward_eligible'] and p['child_region'] in
                {'NEAR_HARD','PREFERRED','NEAR_EASY'} for p in pairs)/n,
            'preferred_yield':sum(p['reward_eligible'] and p['child_region']=='PREFERRED' for p in pairs)/n,
            'signed_movement':sum(p['boundary_movement'] for p in pairs if p['reward_eligible'])/n,
            'positive_movement':sum(max(0,p['boundary_movement']) for p in pairs if p['reward_eligible'])/n,
            'away_rate':sum(p['reward_eligible'] and p['boundary_movement']<0 for p in pairs)/n,
            'completion_rate':summary['mean_completion_rate_assessed'],'assessed_count':summary['assessed_count']}
