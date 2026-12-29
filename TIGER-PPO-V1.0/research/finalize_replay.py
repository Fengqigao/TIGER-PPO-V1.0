"""Validate and summarize the complete 448-slot paired replay experiment."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODES = ('fifo', 'cost_only', 'frozen', 'joint')
SEASONS = ('spring', 'summer', 'autumn', 'winter')
LOADS = (.7, .9)
SEEDS = (102, 103, 104)
KEYS = ['season', 'load', 'seed']
METRICS = ['electricity_cost_usd', 'mean_wait_minutes', 'sla_violation_rate', 'gpu_energy_kwh',
           'grid_energy_kwh', 'pv_used_kwh', 'completed', 'voluntary_waits']


def validate(sources):
    frames = [pd.read_csv(Path(source) / 'results.csv') for source in sources]
    data = pd.concat(frames, ignore_index=True)
    index = ['policy', *KEYS]
    duplicates = data[data.duplicated(index, keep=False)]
    for _, group in duplicates.groupby(index):
        if any(group[column].nunique(dropna=False) != 1 for column in group.columns):
            raise ValueError(f'Conflicting duplicate: {group[index].iloc[0].to_dict()}')
    data = data.drop_duplicates(index).sort_values(index).reset_index(drop=True)
    expected = set(itertools.product(MODES, SEASONS, LOADS, SEEDS))
    found = set(data[index].itertuples(index=False, name=None))
    if found != expected:
        raise ValueError(f'Expected 96 unique scenarios; missing {len(expected-found)}, unexpected {len(found-expected)}')
    if not data['all_completed'].astype(str).str.lower().eq('true').all() or not data['completed'].eq(data['arrivals']).all():
        raise ValueError('Incomplete jobs in replay results')
    if not np.isfinite(data[METRICS].to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite metrics')
    if not np.allclose(data.gpu_energy_kwh, data.grid_energy_kwh + data.pv_used_kwh, rtol=1e-8, atol=1e-7):
        raise ValueError('Energy accounting mismatch')
    if (data[METRICS] < 0).any().any() or (data.sla_violation_rate > 1).any():
        raise ValueError('Invalid metric range')
    for _, group in data.groupby(KEYS):
        for col in ('workload_sha256', 'energy_sha256', 'energy_start_index', 'arrivals'):
            if group[col].nunique() != 1:
                raise ValueError(f'Unmatched pair in {col}: {group[KEYS].iloc[0].to_dict()}')
        if not np.allclose(group.gpu_energy_kwh, group.gpu_energy_kwh.iloc[0], rtol=1e-8, atol=1e-7):
            raise ValueError('Total job energy differs across paired policies')
    return data


def stats(data):
    summary = []
    paired_rows = []
    rng = np.random.default_rng(448)
    for label, subset in [('all', data), *[(str(load), data[data.load == load]) for load in LOADS]]:
        baseline = subset[subset.policy == 'fifo'].set_index(KEYS).sort_index()
        for mode in MODES:
            result = subset[subset.policy == mode].set_index(KEYS).sort_index()
            delta = baseline.electricity_cost_usd.to_numpy() - result.electricity_cost_usd.to_numpy()
            base = baseline.electricity_cost_usd.to_numpy()
            samples = rng.integers(0, len(delta), (10000, len(delta)))
            denominators = base[samples].sum(axis=1)
            bootstrap = np.divide(delta[samples].sum(axis=1)*100, denominators,
                                  out=np.zeros_like(denominators), where=denominators>0)
            low, high = np.quantile(bootstrap, [0.025, 0.975])
            summary.append(dict(scope=label, policy=mode, paired_scenarios=len(result),
                                mean_cost_usd=float(result.electricity_cost_usd.mean()),
                                cost_savings_usd=float(delta.sum()),
                                cost_savings_pct=float(delta.sum()/base.sum()*100),
                                savings_bootstrap_ci_low_pct=float(low), savings_bootstrap_ci_high_pct=float(high),
                                mean_wait_minutes=float(result.mean_wait_minutes.mean()),
                                mean_sla_violation_pct=float(result.sla_violation_rate.mean()*100),
                                pv_used_kwh=float(result.pv_used_kwh.sum()),
                                pv_share_of_gpu_demand_pct=float(result.pv_used_kwh.sum()/result.gpu_energy_kwh.sum()*100),
                                mean_grid_kwh=float(result.grid_energy_kwh.mean()),
                                jobs_completed=int(result.completed.sum()),
                                voluntary_waits=int(result.voluntary_waits.sum())))
            if label == 'all':
                for idx, saved in zip(result.index, delta):
                    row = result.loc[idx]
                    paired_rows.append(dict(season=idx[0], load=idx[1], seed=idx[2], policy=mode,
                                            fifo_cost_usd=float(baseline.loc[idx].electricity_cost_usd),
                                            cost_usd=float(row.electricity_cost_usd), saved_usd=float(saved),
                                            waiting_delta_minutes=float(row.mean_wait_minutes-baseline.loc[idx].mean_wait_minutes)))
    return pd.DataFrame(summary), pd.DataFrame(paired_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = validate(args.sources)
    summary, paired = stats(data)
    args.output.mkdir(parents=True, exist_ok=False)
    data.to_csv(args.output / 'results.csv', index=False)
    data.to_json(args.output / 'results.json', orient='records', indent=2)
    summary.to_csv(args.output / 'summary.csv', index=False)
    summary.to_json(args.output / 'summary.json', orient='records', indent=2)
    paired.to_csv(args.output / 'paired.csv', index=False)
    audit = dict(validated=True, policy_runs=len(data), scenarios=24, capacity=448,
                 policies=list(MODES), paired_workload_and_energy=True, all_jobs_completed=True,
                 bootstrap_repetitions=10000, bootstrap_seed=448, jobs=int(data.completed.sum()))
    (args.output / 'validation.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(json.dumps(audit), flush=True)
    print(summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
