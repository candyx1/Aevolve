"""One optimizer mutation and eight anchored children against the fixed Llama baseline."""
import argparse
import asyncio
import json
import os
import copy
import shutil
from pathlib import Path
from .r62_anchored import read, atomic_json, coarse, review_relations, pair_traces, summarize_pairs
from .r62_target_offline import replay
from .r62_target_retest import configure, load_candidates, run as retest
from .r6_config import resolve_config
from .r62_pro_editor import prepare
from .r61_optimizer import optimize
from .r61_generation import validate_effect
from .contracts import stable_hash, SolverConfig
from ..regenerate_schema import GeneratorProgram, LineageContext
from ..regenerate_v3_runtime import ChatEndpoint, RegenerateV3ReliabilityRuntime, V3RuntimeConfig


def resume_dependency_fix(output, work, identity):
    """Reuse only the audited missing-field version with otherwise identical inputs."""
    if (work/'completed_reliability.json').exists():return
    expected=copy.deepcopy(identity)
    expected['code']='5ca6d57155f8368373b9bcb015a7cd76ccf01dbb833dd309df0ded789ec30216'
    for p in expected['pool']['parents']:p.pop('dependency',None)
    expected['pool']['parent_pool_hash']=stable_hash({k:v for k,v in expected['pool'].items() if k!='parent_pool_hash'})
    for manifest in sorted(output.glob('*/manifest.json')):
        if manifest.parent==work or read(manifest)!=expected:continue
        previous=manifest.parent
        if not (previous/'completed_reliability.json').exists():continue
        mutation=read(previous/'mutation.json');generated=read(previous/'completed_reliability.json')
        if mutation.get('evaluation_status')!='COMPLETE' or generated['metrics']['evaluation_status']!='COMPLETE':continue
        if stable_hash(generated['program'])!=stable_hash(mutation['child']):
            raise ValueError('Saved child program does not match mutation')
        for name in ('optimizer','reliability'):
            if (previous/name).exists():shutil.copytree(previous/name,work/name,dirs_exist_ok=True)
        atomic_json(work/'mutation.json',mutation)
        atomic_json(work/'completed_reliability.json',generated)
        atomic_json(work/'resume_provenance.json',{'reason':'MISSING_DEPENDENCY_FIELD_ONLY',
            'source':str(previous.resolve()),'source_manifest_hash':stable_hash(expected),
            'reliability_hash':stable_hash(generated)})
        print('Resumed saved optimizer and completed reliability; no regeneration required.',flush=True)
        return


async def run(args):
    root=Path(__file__).resolve().parents[1]
    baseline=replay(args.source,args.output/'baseline_replay')
    traces=read(Path(baseline['work_dir'])/'candidate_traces.json')
    if len(traces)!=8 or any(t['solve_rate_given_complete'] is None for t in traces):
        raise ValueError('Baseline requires eight resolved parents')
    source=args.source
    if not (source/'manifest.json').exists():source=source/Path(read(source/'result.json')['work_dir']).name
    bm=read(source/'manifest.json');sampling=bm['sampling']['sampling_config']
    if sampling['model']!='llama-3.1-8b-instruct':raise ValueError('Expected Llama baseline')
    pro=Path(bm['source'])
    if not pro.exists():
        pro=root/'artifacts'/bm['source'].split('/artifacts/',1)[1]
    verified={c['sample_id']:c for c in load_candidates(pro)}
    reliable=read(pro/'completed_reliability.json')
    proposals={r['slot_id']:r['proposal'] for r in reliable['proposals']}
    for c in traces:
        v=verified[c['sample_id']]
        if any(c[k]!=v[k] for k in ('problem','gold_answer','slot_id')):raise ValueError('Baseline identity mismatch')
    cfg=resolve_config(configure(prepare(read(args.config))))
    if cfg['target']['checkpoint_fingerprint']!=sampling['checkpoint_fingerprint']:
        raise ValueError('Llama checkpoint differs from baseline')
    if cfg['managed_services']['target']!=bm['deployment']['target']:
        raise ValueError('Target deployment differs from baseline; keep original GPU/context settings')
    cfg['seed']=sampling['seed']
    context=LineageContext.read(cfg['context_path'])
    parents=[{'parent_id':c['sample_id'],'problem':c['problem'],
        'dependency':proposals[c['slot_id']]['certificate']['dependency'],
        'mechanism_summary':json.dumps(proposals[c['slot_id']]['certificate']),
        'behavior':coarse(c['region']),'solve_rate':c['solve_rate_given_complete'],
        'gold_answer':c['gold_answer'],'records':c['records']} for c in traces]
    pool={'parents':parents,'children_per_parent':1}
    pool['parent_pool_hash']=stable_hash(pool)
    program=GeneratorProgram.model_validate_json(json.dumps(reliable['program']))
    identity={'baseline_manifest':bm,'baseline_replay':read(Path(baseline['work_dir'])/'manifest.json'),
              'config':cfg,'program':program.model_dump(mode='json'),'pool':pool,
              'code':stable_hash(Path(__file__).read_text(encoding='utf-8'))}
    work=args.output/stable_hash(identity);atomic_json(work/'manifest.json',identity)
    atomic_json(work/'baseline.json',baseline);atomic_json(work/'parent_pool.json',pool)
    if args.audit:return {'evaluation_status':'COMPLETE','mode':'ONE_ITERATION_AUDIT','work_dir':str(work),'new_api_calls':0}
    if not cfg.get('allow_paid_api'):raise ValueError('allow_paid_api=true required in config')
    resume_dependency_fix(args.output,work,identity)
    mutation_path=work/'mutation.json'
    mutation=read(mutation_path) if mutation_path.exists() else await optimize(program,baseline['after'],cfg['optimizer'],work/'optimizer')
    atomic_json(mutation_path,mutation)
    if mutation['evaluation_status']!='COMPLETE':return mutation
    child=GeneratorProgram.model_validate_json(json.dumps(mutation['child']));validate_effect(program,child)
    if child.output.attempted_candidates!=8:raise ValueError('Exactly eight children required')
    def endpoint(name):
        values=dict(cfg[name]);values.pop('api_bases',None)
        env=values.pop('api_key_env','DEEPSEEK_API_KEY')
        return ChatEndpoint(**values,api_key=os.environ.get(env,''))
    saved=work/'completed_reliability.json'
    if saved.exists():generated=read(saved)
    else:
        runtime=RegenerateV3ReliabilityRuntime(context,V3RuntimeConfig(output_dir=work/'reliability',
            run_id=stable_hash(identity),editor_endpoint=endpoint('editor'),verifier_endpoint=endpoint('verifier'),
            gold_config=SolverConfig(**cfg['gold']),anchored_pool=pool,anchored_variant='full'))
        try:generated=await runtime.evaluate_program(child)
        finally:await runtime.aclose()
        atomic_json(saved,generated)
    if generated['metrics']['evaluation_status']!='COMPLETE':
        raise ValueError('Child reliability evaluation incomplete; resume before scoring')
    relations=await review_relations(generated,pool,endpoint('relation' if 'relation' in cfg else 'verifier'),work)
    props={p['slot_id']:p['proposal'] for p in generated['proposals']}
    candidates=[{'slot_id':r['slot_id'],'sample_id':r['pair']['problem_id'],
        'problem':props[r['slot_id']]['problem'],'gold_answer':r['pair']['normalized_answer'],
        'answer_type':props[r['slot_id']]['answer_type']} for r in generated['results'] if r['gold_pass'] and r['structure_pass']]
    # Supply only verified children; rejected slots remain in the attempted denominator.
    measurement=work/'target_source'
    atomic_json(measurement/'manifest.json',{'live_config':cfg})
    atomic_json(measurement/'completed_reliability.json',generated)
    atomic_json(measurement/'candidate_traces.json',candidates)
    measured=await retest(measurement,work/'target',candidates=candidates,instruction=sampling['instruction'])
    child_traces=read(Path(measured['work_dir'])/'candidate_traces.json')
    pairs=pair_traces(generated,pool,relations,candidates,child_traces)
    movement=summarize_pairs(pairs,8)
    result={'evaluation_status':'COMPLETE','mode':'ONE_LLAMA_OPTIMIZER_ITERATION',
        'baseline':baseline['after'],'optimizer':mutation,'child':measured['after'],
        'movement':movement,'score':movement['movement_score'],
        'moderate_yield_delta':measured['after']['moderate_difficulty_yield']-baseline['after']['moderate_difficulty_yield'],
        'gradient_status':'NOT_RUN','formal_claims_allowed':False,'work_dir':str(work.resolve())}
    atomic_json(work/'parent_child_traces.json',pairs);atomic_json(work/'result.json',result)
    return result


def main():
    import signal
    from .r6_services import terminate_owned
    def stop(signum,frame):terminate_owned();raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=root/'artifacts/r62_target_llama8b_4replicas')
    p.add_argument('--output',type=Path,default=root/'artifacts/r62_llama_iteration1')
    p.add_argument('--config',type=Path,default=root/'r6_live.json')
    p.add_argument('--audit',action='store_true');args=p.parse_args()
    result=asyncio.run(run(args));atomic_json(args.output/'result.json',result)
    print(json.dumps(result,indent=2))
    if result['evaluation_status']!='COMPLETE':raise SystemExit(1)


if __name__=='__main__':main()
