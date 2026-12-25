"""Offline reward replay: TOO_CLOSE remains descriptive, not a veto."""
import argparse
import json
from pathlib import Path
from .r62_anchored import read, atomic_json, pair_traces, summarize_pairs, MOVEMENT_VERSION
from .behavioral_difficulty import candidate_trace
from .contracts import stable_hash


def replay(source,output):
    if not (source/'parent_child_traces.json').exists():
        source=source/Path(read(source/'result.json')['work_dir']).name
    reliable=read(source/'completed_reliability.json');pool=read(source/'parent_pool.json')
    relations=read(source/'parent_child_relation/relations.json')
    target=source/'target';target=target/Path(read(target/'result.json')['work_dir']).name
    candidates=read(target/'candidate_traces.json')
    traces=[candidate_trace(c['records'],gold=c['gold_answer'],gold_valid=c['gold_valid'],structure_valid=c['structure_valid']) for c in candidates]
    pairs=pair_traces(reliable,pool,relations,candidates,traces)
    manifest={'policy':MOVEMENT_VERSION,'source':str(source.resolve()),
              'input_hash':stable_hash([reliable,pool,relations,candidates]),
              'scoring_source':stable_hash(Path(__file__).with_name('r62_anchored.py').read_text(encoding='utf-8'))}
    work=output/stable_hash(manifest)
    result={'evaluation_status':'COMPLETE','mode':'OFFLINE_RELATION_REWARD_REPLAY','new_api_calls':0,
            'before':read(source/'result.json')['movement'],'after':summarize_pairs(pairs,8),
            'work_dir':str(work.resolve()),'formal_claims_allowed':False}
    atomic_json(work/'manifest.json',manifest);atomic_json(work/'parent_child_traces.json',pairs)
    atomic_json(work/'result.json',result);atomic_json(output/'result.json',result)
    return result


def main():
    root=Path(__file__).resolve().parents[1];p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=root/'artifacts/r62_llama_iteration1')
    p.add_argument('--output',type=Path,default=root/'artifacts/r62_llama_iteration1_close_allowed')
    a=p.parse_args();print(json.dumps(replay(a.source,a.output),indent=2))


if __name__=='__main__':main()
