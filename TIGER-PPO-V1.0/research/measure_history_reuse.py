"""Measure repeat frequency of exact history-encoder inputs in a proven replay."""
import argparse, json
from pathlib import Path
from collections import OrderedDict
import numpy as np
from tiger_ppo.policy_loader import LoadedPolicy

p=argparse.ArgumentParser();p.add_argument('paths',nargs=4);a=p.parse_args();loaded=LoadedPolicy(*a.paths)
for load,seed in [(.7,102),(.9,103)]:
    key=dict(policy='cost_only',season='spring',load=load,seed=seed)
    events=[json.loads(line) for line in Path('outputs/full448-new/events.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    selected=[e for e in events if all(e.get(k)==v for k,v in key.items()) and e['event']=='start']
    model=loaded.select('cost_only');env,audit=loaded.replay('spring',24,load,seed)
    starts={}
    for e in selected:starts.setdefault(e['minute'],[]).append(e['job'])
    cache=OrderedDict();calls=hits=0
    while not env.done:
        action=starts.get(env.t,[])
        candidates,mask=env.candidates()
        if candidates and int(mask.sum())!=1:
            obs=env.observe(); k=tuple(np.unique(obs['peers']).tolist());calls+=1
            if k in cache:hits+=1;cache.move_to_end(k)
            else:
                cache[k]=None
                if len(cache)>2048:cache.popitem(last=False)
        env.execute(action.pop(0) if action else None)
    print(json.dumps(dict(load=load,seed=seed,unique_calls=calls,cache_hits=hits,hit_rate=hits/calls)),flush=True)
