"""Four-replica heldout diagnostic after the gradient worker exits."""
import argparse
import asyncio
import os
from pathlib import Path
from .r62_static_utility import read, workdir
from .r62_anchored import atomic_json
from .contracts import stable_hash
from .r6_config import checkpoint_fingerprint
from .r62_target_retest import run as retest, PROMPT


def configure_test_environment(model):
    os.environ['R62_TARGET_PROFILE']='llama8b'
    os.environ['TARGET_MODEL_DIR']=str(model)
    os.environ['TARGET_MAX_NUM_SEQS']='32'
    # Match the two-round launcher: existing serialized compiler artifacts on
    # gpu04 can fail checksum validation before any target request is served.
    os.environ.setdefault('VLLM_DISABLE_COMPILE_CACHE','1')


async def run(args):
    source=workdir(args.source,'manifest.json')
    cfg=read(source/'manifest.json')['config']
    expected=cfg['target']['checkpoint_fingerprint']
    if checkpoint_fingerprint(args.model)!=expected:
        raise ValueError('Test checkpoint differs from gradient/target checkpoint')
    split=read(args.split)
    if split['split_hash']!=stable_hash({k:v for k,v in split.items() if k!='split_hash'}):
        raise ValueError('Split fingerprint mismatch')
    configure_test_environment(args.model)
    prepared=args.output/'source'/split['split_hash']
    atomic_json(prepared/'manifest.json',{'live_config':cfg,'split_hash':split['split_hash']})
    atomic_json(prepared/'candidate_traces.json',split['test'])
    atomic_json(prepared/'completed_reliability.json',{'origin':'DATASET_TEST_REFERENCE_NOT_GENERATED','split_hash':split['split_hash']})
    result=await retest(prepared,args.output/'measurement',candidates=split['test'],instruction=PROMPT)
    traces=read(Path(result['work_dir'])/'candidate_traces.json')
    attempted=sum(t['attempted_trials'] for t in traces)
    correct=sum(t['correct_trials'] for t in traces)
    completed=sum(t['completed_trials'] for t in traces)
    result.update(mode='FROZEN_TEST4_BASELINE',split_hash=split['split_hash'],test_count=len(split['test']),
                  training_steps=0,test_attempted_trials=attempted,test_correct_trials=correct,
                  test_completed_trials=completed,test_accuracy_all_trials=correct/attempted if attempted else None,
                  test_accuracy_completed=correct/completed if completed else None,
                  interpretation='Untrained checkpoint diagnostic; not a post-LoRA result or new independent benchmark.')
    atomic_json(args.output/'result.json',result)
    return result


def main():
    import json
    p=argparse.ArgumentParser(__doc__)
    for name in ('source','split','model','output'):p.add_argument('--'+name,type=Path,required=True)
    print(json.dumps(asyncio.run(run(p.parse_args())),indent=2))


if __name__=='__main__':main()
