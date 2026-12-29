"""Publish complete replay evidence for the Web console and audit every trace."""
from pathlib import Path
import json
import math

from research.finalize_replay import MODES, SEASONS, LOADS, SEEDS, validate

ROOT = Path('outputs')
FINAL = ROOT/'full448-validated'
KEYS = ('policy','season','load','seed')


def trace_segments(path):
    completed={}; active={}
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            try: event=json.loads(line)
            except json.JSONDecodeError: continue
            if not all(k in event for k in KEYS):
                continue
            key=tuple(event[k] for k in KEYS)
            kind=event.get('event')
            if kind=='scenario':
                active[key]=[event]
            elif kind=='cache_fallback' and key in active:
                active[key]=[active[key][0], event]
            elif kind=='result' and key in active:
                active[key].append(event)
                segment=active.pop(key)
                starts=[e["job"] for e in segment if e["event"]=="start"]
                if len(starts)==event["completed"]==len(set(starts)):
                    completed[key]=segment
            elif key in active:
                active[key].append(event)
    return completed


def main():
    validated=validate([ROOT/'full448-new',ROOT/'full448-frozen',ROOT/'full448-joint'])
    published=validate([FINAL])
    if not validated.equals(published):
        raise ValueError('Published result table differs from validated sources')
    sources=[ROOT/name/'events.jsonl' for name in ('full448-new','full448-frozen','full448-joint','full448-joint-autumn-tail','full448-joint-winter-tail')]
    traces={}
    for path in sources:
        for key,events in trace_segments(path).items():
            if key in traces:
                if traces[key][-1]!=events[-1]:
                    raise ValueError(f'Trace result differs for {key}')
            else:
                traces[key]=events
    totals={'policy_runs':0,'started_jobs':0,'samples':0,'max_used_gpus':0,'voluntary_wait_events':0}
    target=FINAL/'events.jsonl'
    temp=target.with_suffix('.jsonl.tmp')
    with temp.open('w',encoding='utf-8') as out:
        for mode in MODES:
            for season in SEASONS:
                for load in LOADS:
                    for seed in SEEDS:
                        key=(mode,season,load,seed)
                        events=traces[key]; result=events[-1]; scenario=events[0]
                        starts=[e for e in events if e['event']=='start']
                        ids=[e['job'] for e in starts]
                        if len(ids)!=result['completed'] or len(ids)!=len(set(ids)) or len(ids)!=result['arrivals']:
                            raise ValueError(f'Invalid start trace: {key}')
                        if scenario['workload_sha256']!=result['workload_sha256'] or scenario['energy_sha256']!=result['energy_sha256']:
                            raise ValueError(f'Trace provenance mismatch: {key}')
                        for e in starts:
                            if not 0<e['gpus']<=e['free']<=448:
                                raise ValueError(f'Overcapacity start: {key}')
                            totals['max_used_gpus']=max(totals['max_used_gpus'],448-e['free']+e['gpus'])
                        for e in events:
                            if e['event']=='sample':
                                vals=[e['pv_w'],e['price'],e['cost'],*map(float,e['horizon_minutes']),*(x for row in e['forecast'] for x in row)]
                                if not all(math.isfinite(x) for x in vals) or not 0<=e['used']<=448:
                                    raise ValueError(f'Invalid sample: {key}')
                                totals['samples']+=1
                            if e['event']=='wait':totals['voluntary_wait_events']+=1
                            out.write(json.dumps(e,allow_nan=False)+'\n')
                        totals['policy_runs']+=1;totals['started_jobs']+=len(ids)
        out.write(json.dumps({'event':'finished','count':96})+'\n')
    temp.replace(target)
    (FINAL/'trace_validation.json').write_text(json.dumps(totals,indent=2),encoding='utf-8')
    print(json.dumps(totals,indent=2))

if __name__=='__main__':main()
