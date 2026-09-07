"""Offline KBU reuse and frozen-probe LoRA gradient diagnostics for two rounds."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
import httpx
from .contracts import PairResult, stable_hash
from .supervision import training_text
from .utility import load_probe
from .behavioral_difficulty import candidate_trace
from .r62_anchored import atomic_json


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def workdir(path, marker):
    return path if (path/marker).exists() else path/Path(read(path/'result.json')['work_dir']).name


def portable(path):
    path = str(path)
    if Path(path).exists():
        return Path(path)
    root = Path(__file__).resolve().parents[1]
    for name, base in [('Aevolve', root), ('EvalTree', root.parent/'EvalTree')]:
        if f'/{name}/' in path:
            return base/path.split(f'/{name}/', 1)[1]
    return Path(path)


def collect(source, context=None, dataset=None, probe_file=None):
    source = workdir(source, 'manifest.json')
    cfg = read(source/'manifest.json')['config']
    split = read(probe_file) if probe_file else None
    if split:
        if split['split_hash'] != stable_hash({k:v for k,v in split.items() if k!='split_hash'}):
            raise ValueError('Probe split fingerprint mismatch')
        probe = split['probe']
        if len(probe)!=12 or len({p['sample_id'] for p in probe})!=12:
            raise ValueError('Require twelve distinct frozen probes')
        test_texts={' '.join(t['problem'].split()) for t in split['test']}
        if any(' '.join(p['input'].split()) in test_texts for p in probe):
            raise ValueError('Probe/test overlap')
    else:
        probe = load_probe(read(context or portable(cfg['context_path'])), dataset or portable(cfg['dataset_path']))
    rows, sampling = [], None
    for number in (1, 2):
        directory = source/f'round_{number}'
        reliable = read(directory/'completed_reliability.json')
        target = workdir(directory/'target', 'candidate_traces.json')
        protocol = read(target/'manifest.json')['sampling']
        if sampling is not None and protocol != sampling:
            raise ValueError('Rounds have different target measurement protocols')
        sampling = protocol
        traces = {c['slot_id']: c for c in read(target/'candidate_traces.json')}
        props = {p['slot_id']: p['proposal'] for p in reliable['proposals']}
        for result in reliable['results']:
            if not (result['gold_pass'] and result['structure_pass']):
                continue
            pair = PairResult.model_validate(result['pair'])
            prop, trace = props[result['slot_id']], traces[result['slot_id']]
            if pair.problem_id != trace['sample_id'] or prop['problem'] != trace['problem'] or pair.normalized_answer != trace['gold_answer']:
                raise ValueError('Candidate/gold/target identity mismatch')
            if len(trace['records']) != sampling['sampling_config']['k']:
                raise ValueError('Incomplete cached target trials')
            behavior = candidate_trace(trace['records'], gold=trace['gold_answer'], gold_valid=True, structure_valid=True)
            rows.append({'round': number, 'slot_id': result['slot_id'], 'sample_id': pair.problem_id,
                         'problem': prop['problem'], 'training_output': training_text(pair),
                         'behavior': behavior, 'records_hash': stable_hash(trace['records'])})
    if not rows:
        raise ValueError('No verified candidates')
    probe_texts = {' '.join(p['input'].split()) for p in probe}
    if any(' '.join(r['problem'].split()) in probe_texts for r in rows):
        raise ValueError('Candidate overlaps frozen probe')
    if split and any(' '.join(r['problem'].split()) in test_texts for r in rows):
        raise ValueError('Candidate overlaps test')
    return {'version': 'R62_STATIC_KBU_GRADIENT_V1', 'sampling': sampling, 'probe': probe,
            'candidates': rows, 'label_policy': 'STORED_CANONICAL_TEACHER_SOLUTION',
            'source': str(source), 'split_hash': split['split_hash'] if split else None,
            'formal_claims_allowed': False}


def validate_worker(worker, manifest):
    expected = manifest['sampling']['sampling_config']['checkpoint_fingerprint']
    if worker.get('checkpoint_fingerprint') != expected:
        raise ValueError('Gradient checkpoint differs from measured target')
    if not worker.get('strict_gradient') or worker.get('gradient_mode') != 'eval_dropout_disabled_no_optimizer_step':
        raise ValueError('Require strict, dropout-disabled gradient worker without optimizer steps')


def validate_gradient(value, worker):
    if value.get('worker_fingerprint') != worker['fingerprint']:
        raise ValueError('Gradient worker identity mismatch')
    for key in ('gradient_alignment', 'gradient_norm', 'target_gradient_norm', 'gradient_inner_product'):
        if not math.isfinite(value[key]):
            raise ValueError('Nonfinite gradient')
    if min(value['gradient_norm'], value['target_gradient_norm']) <= 0 or not -1 <= value['gradient_alignment'] <= 1:
        raise ValueError('Invalid gradient norm/alignment')


def run(args):
    manifest = collect(args.source, args.context, args.dataset, getattr(args,'probe_file',None))
    if args.model:
        from .r6_config import checkpoint_fingerprint
        if checkpoint_fingerprint(args.model) != manifest['sampling']['sampling_config']['checkpoint_fingerprint']:
            raise ValueError('Local checkpoint differs from cached target; do not mix models')
    work = args.output/stable_hash(manifest)
    atomic_json(work/'manifest.json', manifest)
    result = {'evaluation_status': 'AUDIT_COMPLETE', 'mode': 'STATIC_KBU_GRADIENT',
              'candidate_records': len(manifest['candidates']), 'probe_count': len(manifest['probe']),
              'new_target_calls': 0, 'new_editor_calls': 0, 'new_gold_calls': 0,
              'training_steps': 0, 'formal_claims_allowed': False, 'work_dir': str(work)}
    result['region_counts'] = dict(Counter(r['behavior']['region'] for r in manifest['candidates']))
    result['interpretation'] = 'Exploratory raw LoRA gradient cosine at initialization, not a LESS reproduction or proof of training benefit.'
    result['probe_warning'] = 'Only one frozen probe; alignment is specific to that problem.' if len(manifest['probe']) == 1 else None
    if not args.audit:
        with httpx.Client(timeout=args.timeout) as http:
            response = http.get(args.api_base+'/utility-config'); response.raise_for_status()
            worker = response.json(); validate_worker(worker, manifest)
            atomic_json(work/'worker_config.json', worker)
            probe = [{'input': p['input'], 'output': p['output']} for p in manifest['probe']]
            scored, calls = [], 0
            for row in manifest['candidates']:
                body = {'cache_key': stable_hash({'probe': probe, 'worker': worker}), 'probe': probe,
                        'samples': [{'input': row['problem'], 'output': row['training_output']}]}
                cache = work/'gradient_cache'/f'{stable_hash(body)}.json'
                if cache.exists():
                    saved = read(cache)
                    if saved['request'] != body:
                        raise ValueError('Gradient cache request mismatch')
                    value = saved['response']
                else:
                    response = http.post(args.api_base+'/gradient', json=body); response.raise_for_status()
                    value = response.json(); validate_gradient(value, worker)
                    atomic_json(cache, {'request': body, 'response': value}); calls += 1
                validate_gradient(value, worker)
                scored.append({**row, 'gradient': value})
                atomic_json(work/'candidate_metrics.json', scored)
                print(f'Static gradient: {len(scored)}/{len(manifest["candidates"])}', flush=True)
            result.update(evaluation_status='COMPLETE', new_gradient_calls=calls,
                          worker_fingerprint=worker['fingerprint'], gradient_status='COMPLETE')
            result['by_round'] = {}
            for number in (1, 2):
                group = [r for r in scored if r['round'] == number]
                result['by_round'][str(number)] = {
                    'count': len(group),
                    'mean_gradient_alignment': sum(r['gradient']['gradient_alignment'] for r in group)/len(group) if group else None,
                    'region_counts': dict(Counter(r['behavior']['region'] for r in group))}
    else:
        result['gradient_status'] = 'NOT_RUN'
    atomic_json(work/'result.json', result)
    atomic_json(args.output/'result.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--context', type=Path)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--model', type=Path, help='Check local checkpoint identity before GPU startup')
    parser.add_argument('--probe-file', type=Path)
    parser.add_argument('--api-base', default='http://127.0.0.1:8010/v1')
    parser.add_argument('--timeout', type=int, default=1800)
    parser.add_argument('--audit', action='store_true')
    print(json.dumps(run(parser.parse_args()), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
