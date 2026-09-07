"""Reclassify fixed target responses without starting services or calling any API."""
import argparse
import json
from pathlib import Path
from collections import Counter
from .r62_anchored import read, atomic_json
from .contracts import stable_hash
from .behavioral_difficulty import classify_rollout, candidate_trace, aggregate, protocol_identity


def replay(source, output):
    if not (source/'candidate_traces.json').exists():
        result=read(source/'result.json')
        # Resolve remote work_dir by basename within the locally synced directory.
        source=source/Path(result['work_dir']).name
    old=read(source/'candidate_traces.json')
    files=sorted((source/'target_calls').glob('*.json'))
    calls=[(f,read(f)) for f in files]
    manifest={'mode':'OFFLINE_TARGET_FORMAT_REPLAY','source':str(source.resolve()),
              'protocol':protocol_identity({}),
              'inputs':{f.name:stable_hash(r) for f,r in calls},
              'candidates_hash':stable_hash(old)}
    work=output/stable_hash(manifest)
    traces=[];audit=[]
    for c in old:
        selected=[(f,r) for f,r in calls if r['request']['messages'][0]['content'].startswith(c['problem']+'\n')]
        if len(selected)!=8 or len({r['request']['seed'] for f,r in selected})!=8:
            raise ValueError(f"Expected eight unique trials for {c['slot_id']}")
        records=[]
        for f,r in sorted(selected,key=lambda pair:pair[1]['request']['seed']):
            record=classify_rollout(r['response'],c['answer_type'],c['gold_answer'])
            records.append(record)
            audit.append({'slot_id':c['slot_id'],'response_file':str(f.resolve()),
                          'seed':r['request']['seed'],**record})
        trace=candidate_trace(records,gold=c['gold_answer'],gold_valid=c['gold_valid'],structure_valid=c['structure_valid'])
        traces.append({**c,**trace})
    result={'evaluation_status':'COMPLETE','mode':'OFFLINE_TARGET_FORMAT_REPLAY',
            'new_target_calls':0,'new_editor_calls':0,'new_gold_calls':0,
            'before':aggregate(old,len(old)),'after':aggregate(traces,len(old)),
            'outcome_counts':dict(Counter(r['outcome'] for r in audit)),
            'terminal_answers_recovered':sum(r.get('extraction_method')=='EXPLICIT_TERMINAL_ANSWER' for r in audit),
            'work_dir':str(work.resolve()),'score':None,'formal_claims_allowed':False}
    atomic_json(work/'manifest.json',manifest)
    atomic_json(work/'candidate_traces.json',traces)
    atomic_json(work/'audit.json',audit)
    atomic_json(work/'result.json',result)
    atomic_json(output/'result.json',result)
    return result


def main():
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=root/'artifacts/r62_target_llama8b_4replicas')
    p.add_argument('--output',type=Path,default=root/'artifacts/r62_target_llama8b_offline_format')
    a=p.parse_args()
    print(json.dumps(replay(a.source,a.output),indent=2))


if __name__=='__main__':main()
