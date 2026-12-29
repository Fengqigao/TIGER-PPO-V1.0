"""Paired historical experiment runner; original rollout remains authoritative."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import torch
from scheduler_modules.joint_train import rollout
from tiger_ppo.policy_loader import LoadedPolicy
from tiger_ppo.history_cache import exact_history_cache, CacheMismatch

MODES = ('fifo', 'cost_only', 'frozen', 'joint')
SEASONS = ('spring', 'summer', 'autumn', 'winter')
LOADS = (.7, .9)
SEEDS = (102, 103, 104)
KEYS = ('policy', 'season', 'load', 'seed')


def result_key(row):
    return tuple(row[key] for key in KEYS)


def read_completed(output):
    """Only a fully emitted result event is a completed checkpoint boundary."""
    events = Path(output) / 'events.jsonl'
    completed = {}
    if events.exists():
        with events.open(encoding='utf-8') as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get('event') != 'result':
                    continue
                row = {key: value for key, value in event.items() if key != 'event'}
                if not row.get('all_completed') or row['completed'] != row['arrivals']:
                    raise ValueError('Invalid completed result event')
                key = result_key(row)
                if key in completed and completed[key] != row:
                    raise ValueError(f'Conflicting results for {key}')
                completed[key] = row
    return completed


def save_results(output, rows):
    if not rows:
        return
    csv_temp = output / 'results.csv.tmp'
    with csv_temp.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    csv_temp.replace(output / 'results.csv')
    json_temp = output / 'results.json.tmp'
    json_temp.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding='utf-8')
    json_temp.replace(output / 'results.json')


def run(paths, output, modes=MODES, seasons=SEASONS, loads=LOADS, seeds=SEEDS, hours=24, resume=False, cache_proof=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    scenario_keys = list(itertools.product(modes, seasons, loads, seeds))
    completed = read_completed(output) if resume else {}
    if not completed.keys() <= set(scenario_keys):
        raise ValueError('Resume results do not match requested experiment scope')
    settings = dict(paths=[str(Path(path).resolve()) for path in paths], modes=list(modes), seasons=list(seasons),
                    loads=list(loads), seeds=list(seeds), hours=hours, capacity=448)
    config_path = output / 'experiment.json'
    if config_path.exists() and json.loads(config_path.read_text(encoding='utf-8')) != settings:
        raise ValueError('Resume settings differ from original experiment')
    config_path.write_text(json.dumps(settings, indent=2), encoding='utf-8')

    def event(data):
        with (output / 'events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(data, allow_nan=False) + '\n')

    event(dict(event='loading', capacity=448, total=len(scenario_keys), resumed=len(completed)))
    save_results(output, list(completed.values()))
    cache_enabled = False
    if cache_proof is not None:
        proof = json.loads(Path(cache_proof).read_text(encoding="utf-8"))
        if {row["policy"] for row in proof if row.get("matched")} != {"cost_only", "frozen", "joint"}:
            raise ValueError("All three learned policies must pass cache equivalence first")
        cache_enabled = True
    interpolation_proof = output.parent / "interpolation-verification.json"
    if resume and interpolation_proof.exists():
        evidence = json.loads(interpolation_proof.read_text(encoding="utf-8"))
        if evidence.get("recomputed_exact") is True and evidence.get("max_abs_error") == 0:
            from tiger_ppo.cpu_interpolation import install_cpu_interpolation
            install_cpu_interpolation()
            event(dict(event="runtime", independent_cpu_interpolation=True))
    loaded = LoadedPolicy(*paths)
    selected_mode = None
    restore = None
    for mode, season, load, seed in scenario_keys:
        scenario = (mode, season, load, seed)
        if scenario in completed:
            continue
        if selected_mode != mode:
            if restore is not None:
                restore()
                restore = None
            model = loaded.select('cost_only' if mode == 'fifo' else mode)
            selected_mode = mode
            if cache_enabled and mode != 'fifo':
                restore, _ = exact_history_cache(model)
        env, audit = loaded.replay(season, hours, load, seed)
        key = dict(policy=mode, season=season, load=load, seed=seed)
        event(dict(event='scenario', **key, **audit, cached_history=restore is not None))
        original = env.execute
        last = -1

        def execute(action):
            nonlocal last
            if action is not None:
                event(dict(event='start', **key, minute=env.t, job=int(action),
                           gpus=env.instances[action][1].gpus, free=env.free))
            elif mode != 'fifo' and env.candidates()[0]:
                event(dict(event='wait', **key, minute=env.t, free=env.free, queue=len(env.wait)))
            if env.t != last and env.t % 30 == 0:
                last = env.t
                seconds = env.t * env.args.slot_seconds
                pv, price = env.energy.values(env.start, seconds)
                obs = env.energy.observation(env.start, seconds, env.args.energy_lookback, env.offsets * 60)
                with torch.inference_mode():
                    forecast = model.pv(obs).tolist()
                event(dict(event='sample', **key, minute=env.t, queue=len(env.wait), running=len(env.active),
                           used=448-env.free, pv_w=float(pv), price=float(price), cost=env.total_cost,
                           forecast=forecast, horizon_minutes=env.offsets.tolist()))
            return original(action)

        env.execute = execute
        try:
            with torch.inference_mode():
                metrics, _ = rollout(model, env, mode)
        except CacheMismatch:
            if restore is None:
                raise
            restore()
            restore = None
            cache_enabled = False
            event(dict(event="cache_fallback", **key))
            env, audit = loaded.replay(season, hours, load, seed)
            original = env.execute
            last = -1
            env.execute = execute
            with torch.inference_mode():
                metrics, _ = rollout(model, env, mode)
        if not metrics['all_completed'] or metrics['completed'] != metrics['arrivals']:
            raise RuntimeError('Incomplete scenario')
        row = {**key, **audit, **metrics}
        event(dict(event='result', **row))
        completed[scenario] = row
        save_results(output, list(completed.values()))
    event(dict(event='finished', count=len(completed)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs=4)
    parser.add_argument('--output', required=True)
    parser.add_argument('--hours', type=float, default=24)
    parser.add_argument('--modes', nargs='+', choices=MODES, default=MODES)
    parser.add_argument('--seasons', nargs='+', choices=SEASONS, default=SEASONS)
    parser.add_argument('--loads', nargs='+', type=float, default=LOADS)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--cache-proof', type=Path)
    args = parser.parse_args()
    run(args.paths, args.output, args.modes, args.seasons, args.loads, args.seeds, args.hours, args.resume, args.cache_proof)
