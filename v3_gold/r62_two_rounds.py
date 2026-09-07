"""Two sequential rule mutations with compact slot feedback and frozen parents."""
import argparse
import asyncio
import copy
import json
import os
from pathlib import Path
from .r62_anchored import read, atomic_json, pair_traces, summarize_pairs, review_relations
from .r62_pair_feedback import build_feedback, editor_pool, comparison_metrics, preferred_retention, VERSION
from .behavioral_difficulty import candidate_trace, aggregate
from .r62_target_retest import configure, run as retest
from .r62_pro_editor import prepare
from .r6_config import resolve_config
from .r61_optimizer import optimize
from .r61_generation import validate_effect
from .contracts import stable_hash, SolverConfig
from ..regenerate_schema import GeneratorProgram, LineageContext
from ..regenerate_v3_runtime import ChatEndpoint, RegenerateV3ReliabilityRuntime, V3RuntimeConfig


def workdir(source, marker):
    if (source/marker).exists():return source
    return source/Path(read(source/'result.json')['work_dir']).name


def load_measurement(source,pool):
    reliable=read(source/'completed_reliability.json')
    target=workdir(source/'target','candidate_traces.json')
    candidates=read(target/'candidate_traces.json')
    # Rebuild eligibility under the current relation gate, never inherit a prior veto.
    candidates=[{**c,**candidate_trace(c['records'],gold=c['gold_answer'],gold_valid=c['gold_valid'],
                    structure_valid=c['structure_valid'])} for c in candidates]
    relations=read(source/'parent_child_relation/relations.json')
    pairs=pair_traces(reliable,pool,relations,candidates,candidates)
    return reliable,candidates,pairs,aggregate(candidates,8)


async def measure(program,cfg,context,pool,instruction,work):
    def endpoint(name):
        values=dict(cfg[name]);values.pop('api_bases',None)
        env=values.pop('api_key_env','DEEPSEEK_API_KEY')
        return ChatEndpoint(**values,api_key=os.environ.get(env,''))
    saved=work/'completed_reliability.json'
    if not saved.exists():
        runtime=RegenerateV3ReliabilityRuntime(context,V3RuntimeConfig(output_dir=work/'reliability',
            run_id=stable_hash({'program':program.fingerprint,'pool':pool,'work':str(work)}),
            editor_endpoint=endpoint('editor'),verifier_endpoint=endpoint('verifier'),
            gold_config=SolverConfig(**cfg['gold']),anchored_pool=pool,anchored_variant='full'))
        try:generated=await runtime.evaluate_program(program)
        finally:await runtime.aclose()
        atomic_json(saved,generated)
    generated=read(saved)
    if generated['metrics']['evaluation_status']!='COMPLETE':raise ValueError('Incomplete reliability stage')
    if stable_hash(generated['program'])!=stable_hash(program.model_dump(mode='json')):
        raise ValueError('Cached reliability belongs to a different program')
    await review_relations(
        generated,pool,endpoint('relation' if 'relation' in cfg else 'verifier'),work)
    props={p['slot_id']:p['proposal'] for p in generated['proposals']}
    candidates=[{'slot_id':r['slot_id'],'sample_id':r['pair']['problem_id'],
        'problem':props[r['slot_id']]['problem'],'gold_answer':r['pair']['normalized_answer'],
        'answer_type':props[r['slot_id']]['answer_type']} for r in generated['results'] if r['gold_pass'] and r['structure_pass']]
    source=work/'target_source'
    atomic_json(source/'manifest.json',{'live_config':cfg})
    atomic_json(source/'completed_reliability.json',generated)
    atomic_json(source/'candidate_traces.json',candidates)
    await retest(source,work/'target',candidates=candidates,instruction=instruction)
    return load_measurement(work,pool)


def progress_result(history):
    values=[h['metrics']['qualified_moderate_yield'] for h in history]
    return {'evaluation_status':'COMPLETE' if len(history)==3 else 'IN_PROGRESS',
            'mode':'TWO_SEQUENTIAL_OPTIMIZER_MUTATIONS','history':history,
            'primary_metric':'qualified_moderate_yield_all_8_slots',
            'consecutive_strict_improvement':all(b>a for a,b in zip(values,values[1:])) if len(values)==3 else None,
            'consecutive_non_decrease':all(b>=a for a,b in zip(values,values[1:])) if len(values)==3 else None,
            'formal_claims_allowed':False,'gradient_status':'NOT_RUN',
            'interpretation':'Feedback and rule changes jointly affect generation; two K=8 rounds are exploratory, not a causal or statistical proof.'}


async def run(args):
    source=workdir(args.source,'parent_child_traces.json')
    old=read(source/'manifest.json');pool=read(source/'parent_pool.json')
    if len(pool['parents'])!=8 or pool['children_per_parent']!=1:raise ValueError('Requires eight frozen parent slots')
    if pool['parent_pool_hash']!=stable_hash({k:v for k,v in pool.items() if k!='parent_pool_hash'}):
        raise ValueError('Parent pool fingerprint mismatch')
    sampling=old['baseline_manifest']['sampling']['sampling_config']
    cfg=resolve_config(configure(prepare(read(args.config))))
    if cfg['target']['model']!='llama-3.1-8b-instruct' or cfg['target']['checkpoint_fingerprint']!=sampling['checkpoint_fingerprint']:
        raise ValueError('Use the original Llama checkpoint and llama8b profile')
    if cfg['managed_services']['target']!=old['baseline_manifest']['deployment']['target']:
        raise ValueError('Target deployment differs from the baseline')
    cfg['seed']=sampling['seed']
    context=LineageContext.read(cfg['context_path'])
    original_context=LineageContext.read(old['config']['context_path'])
    if context.model_dump(mode='json')!=original_context.model_dump(mode='json'):
        raise ValueError('Keep original context and atomic anchor bundles')
    reliable,candidates,pairs,summary=load_measurement(source,pool)
    program=GeneratorProgram.model_validate_json(json.dumps(reliable['program']))
    previous_patch=read(source/'mutation.json')['patch']
    feedback=build_feedback(pool,reliable,candidates,pairs,summary,previous_patch)
    files=['r62_two_rounds.py','r62_pair_feedback.py','r62_anchored.py','r62_target_retest.py',
           'r61_optimizer.py','behavioral_difficulty.py','utility.py']
    manifest={'version':VERSION,'rounds':2,'config':cfg,'pool':pool,
        'source':str(source.resolve()),'source_hash':stable_hash([reliable,candidates,pairs]),
        'instruction':sampling['instruction'],'initial_program':program.model_dump(mode='json'),
        'source_code':{n:stable_hash(Path(__file__).with_name(n).read_text(encoding='utf-8')) for n in files},
        'generator_code':stable_hash((Path(__file__).parents[1]/'regenerate_v3_runtime.py').read_text(encoding='utf-8'))}
    work=args.output/stable_hash(manifest)
    atomic_json(work/'manifest.json',manifest);atomic_json(work/'parent_pool.json',pool)
    atomic_json(work/'initial_feedback.json',feedback)
    if args.audit:return {'evaluation_status':'COMPLETE','mode':'TWO_ROUND_AUDIT','new_api_calls':0,'work_dir':str(work.resolve())}
    if not cfg.get('allow_paid_api'):raise ValueError('allow_paid_api=true required')
    history=[{'round':0,'program':program.fingerprint,'metrics':comparison_metrics(summary,pairs),'summary':summary}]
    previous_pool=pool
    for number in (1,2):
        feedback['recent_programs']=[{k:h[k] for k in ('round','program','metrics')} for h in history[-6:]]
        print(f'Optimizer round {number}/2; fixed parents=8',flush=True)
        round_dir=work/f'round_{number}';atomic_json(round_dir/'optimizer_feedback.json',feedback)
        # optimize() uses content-keyed raw/result caches, including the full slot feedback.
        mutation=await optimize(program,feedback,cfg['optimizer'],round_dir/'optimizer')
        atomic_json(round_dir/'mutation.json',mutation)
        if mutation['evaluation_status']!='COMPLETE':
            result={**progress_result(history),'evaluation_status':mutation['evaluation_status'],
                    'failed_round':number,'optimizer':mutation,'work_dir':str(work.resolve())}
            atomic_json(args.output/'result.json',result);return result
        child=GeneratorProgram.model_validate_json(json.dumps(mutation['child']));validate_effect(program,child)
        if child.output.attempted_candidates!=8:raise ValueError('Do not change the eight-slot budget')
        actual_pool=editor_pool(pool,feedback,reliable,program,previous_pool)
        atomic_json(round_dir/'editor_parent_pool.json',actual_pool)
        reliable,candidates,pairs,summary=await measure(child,cfg,context,actual_pool,sampling['instruction'],round_dir)
        metrics=comparison_metrics(summary,pairs)
        entry={'round':number,'program':child.fingerprint,'patch':mutation['patch'],'summary':summary,
               'preferred_retention':preferred_retention(feedback,pairs),
               'metrics':metrics,'movement':summarize_pairs(pairs,8),
               'delta_from_previous':{k:metrics[k]-history[-1]['metrics'][k] for k in metrics}}
        history.append(entry);atomic_json(round_dir/'parent_child_traces.json',pairs);atomic_json(round_dir/'result.json',entry)
        # Advance along the actual chain even if worse: no silent selection of only successful rounds.
        program=child;previous_patch=mutation['patch']
        previous_pool=actual_pool
        feedback=build_feedback(pool,reliable,candidates,pairs,summary,previous_patch)
        result={**progress_result(history),'work_dir':str(work.resolve())}
        atomic_json(work/'result.json',result);atomic_json(args.output/'result.json',result)
    return result


def main():
    import signal
    from .r6_services import terminate_owned
    def stop(signum,frame):terminate_owned();raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    root=Path(__file__).resolve().parents[1];p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=root/'artifacts/r62_llama_iteration1')
    p.add_argument('--config',type=Path,default=root/'r6_live.json')
    p.add_argument('--output',type=Path,default=root/'artifacts/r62_llama_two_rounds')
    p.add_argument('--audit',action='store_true');a=p.parse_args()
    result=asyncio.run(run(a));print(json.dumps(result,indent=2))
    if result['evaluation_status']!='COMPLETE':raise SystemExit(1)


if __name__=='__main__':main()
