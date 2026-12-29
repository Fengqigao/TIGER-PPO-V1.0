"""Paired seed-block sensitivity analysis for matched historical scenarios."""
import argparse
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd

KEYS = ['season', 'load', 'seed']


def analyze(data):
    rows = []
    for scope, frame in [('all', data), ('0.7', data[data.load == .7]), ('0.9', data[data.load == .9])]:
        base = frame[frame.policy == 'fifo'].set_index(KEYS).sort_index()
        for mode in ('cost_only', 'frozen', 'joint'):
            policy = frame[frame.policy == mode].set_index(KEYS).sort_index()
            if not base.index.equals(policy.index):
                raise ValueError('Unmatched scenario')
            saving = base.electricity_cost_usd - policy.electricity_cost_usd
            grouped = pd.DataFrame({'saving': saving, 'baseline': base.electricity_cost_usd}).groupby(level='seed').sum()
            blocks = grouped.to_numpy()
            picks = list(product(range(len(blocks)), repeat=len(blocks)))
            ratios = [100*blocks[list(indices),0].sum()/blocks[list(indices),1].sum() for indices in picks]
            flips = [abs(np.dot(sign, blocks[:,0])) for sign in product((-1,1), repeat=len(blocks))]
            p_value = np.mean(np.asarray(flips)>=abs(blocks[:,0].sum())-1e-12)
            rows.append(dict(scope=scope, policy=mode, scenarios=len(saving), independent_seed_blocks=len(blocks),
                             savings_pct=float(100*saving.sum()/base.electricity_cost_usd.sum()),
                             seed_block_ci_low_pct=float(np.quantile(ratios,.025)),
                             seed_block_ci_high_pct=float(np.quantile(ratios,.975)),
                             exact_seed_signflip_p=float(p_value),
                             wins=int((saving>1e-10).sum()), ties=int((abs(saving)<=1e-10).sum()),
                             losses=int((saving< -1e-10).sum()),
                             mean_wait_delta_min=float((policy.mean_wait_minutes-base.mean_wait_minutes).mean()),
                             mean_sla_delta_pp=float((policy.sla_violation_rate-base.sla_violation_rate).mean()*100),
                             pv_energy_delta_kwh=float(policy.pv_used_kwh.sum()-base.pv_used_kwh.sum())))
    return pd.DataFrame(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);args=parser.parse_args()
    results=pd.read_csv(args.directory/'results.csv')
    if len(results)!=96 or not (args.directory/'validation.json').exists():
        raise ValueError('Run full validation before seed-block analysis')
    stats=analyze(results)
    stats.to_csv(args.directory/'seed_block_statistics.csv',index=False)
    stats.to_json(args.directory/'seed_block_statistics.json',orient='records',indent=2)
    print(stats.to_string(index=False))


if __name__=='__main__':main()
