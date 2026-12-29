"""Check cached replay decisions against an already completed original replay."""
import argparse
import json
from pathlib import Path
import time
import torch
from scheduler_modules.joint_train import rollout
from tiger_ppo.history_cache import cache_history_encoder
from tiger_ppo.policy_loader import LoadedPolicy


def check(loaded, mode, original_path):
    rows = []
    actions = []
    key = dict(policy=mode, season='spring', load=.7, seed=102)
    for line in (original_path/'events.jsonl').read_text(encoding='utf-8').splitlines():
        event = json.loads(line)
        if not all(event.get(k)==v for k,v in key.items()):
            continue
        if event['event']=='start':
            actions.append((event['minute'],event['job']))
        elif event['event']=='result':
            rows.append(event)
    if len(rows)!=1:
        raise ValueError('Expected one completed uncached reference')
    model=loaded.select(mode)
    original, cache=cache_history_encoder(model)
    env,audit=loaded.replay('spring',24,.7,102)
    seen=[]
    execute=env.execute
    def action(a):
        if a is not None: seen.append((env.t,int(a)))
        return execute(a)
    env.execute=action
    t=time.monotonic()
    with torch.inference_mode():
        metrics,_=rollout(model,env,mode)
    model.history_encoder.forward=original
    assert audit['workload_sha256']==rows[0]['workload_sha256']
    assert audit['energy_start_index']==rows[0]['energy_start_index']
    assert seen==actions, f'{mode}: start action mismatch'
    for k,v in metrics.items():
        assert v==rows[0][k], f'{mode}: metric mismatch {k}: {v} vs {rows[0][k]}'
    return dict(policy=mode, actions=len(seen), cached_graphs=len(cache), seconds=time.monotonic()-t, matched=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs=4);p.add_argument('--output',required=True);a=p.parse_args();loaded=LoadedPolicy(*a.paths)
    out=[]
    for mode, folder in [('cost_only','full448-new'),('frozen','full448-frozen'),('joint','full448-joint')]:
        row=check(loaded,mode,Path('outputs')/folder);out.append(row);print(json.dumps(row),flush=True);Path(a.output).write_text(json.dumps(out,indent=2),encoding='utf-8')

if __name__=='__main__':main()
