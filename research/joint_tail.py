"""Use CPU capacity released by completed shards to finish Joint PPO earlier."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

SEASONS = ('spring', 'summer', 'autumn', 'winter')
LOADS = (.7, .9)
SEEDS = (102, 103, 104)
ALL = set(itertools.product(SEASONS, LOADS, SEEDS))


def completed(path):
    rows = {}
    if not path.exists():
        return rows
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if data.get('event') != 'result':
                continue
            key = (data['policy'], data['season'], data['load'], data['seed'])
            if not data.get('all_completed') or data['completed'] != data['arrivals']:
                raise ValueError(f'Incomplete result {key}')
            if key in rows and rows[key] != data:
                raise ValueError(f'Conflicting result {key}')
            rows[key] = data
    return rows


def append(path, rows):
    if not rows:
        return
    payload = ''.join(json.dumps(row, allow_nan=False) + '\n' for row in rows).encode('utf-8')
    with path.open('ab') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def stop_original_joint(root):
    from research.supervise_replay import workers
    import re
    pattern = r'outputs[\\/]full448-joint(?:["\s]|$)'
    matches = [row for row in workers() if re.search(pattern, row['CommandLine'])]
    ids = {row['ProcessId'] for row in matches}
    targets = [row for row in matches if row['ParentProcessId'] in ids] or matches
    for row in targets:
        command = (f'$p=Get-CimInstance Win32_Process -Filter "ProcessId={row["ProcessId"]}"; '
                   f"if($p -and $p.CommandLine -match ' -m tiger_ppo.replay_runner ' -and "
                   f"$p.CommandLine -match '{pattern}') {{ Stop-Process -Id $p.ProcessId -ErrorAction Stop }}")
        subprocess.run(['powershell.exe', '-NoProfile', '-Command', command], check=True, timeout=30)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs=4)
    args = parser.parse_args()
    root = Path('outputs').resolve()
    original = root / 'full448-joint' / 'events.jsonl'
    proof = root / 'history-cache-verification.json'
    processes = {}
    attempts = {'autumn': 0, 'winter': 0}
    while True:
        if (root/'full448-validated'/'validation.json').exists():
            return
        base = completed(original)
        fifo = completed(root / 'full448-new' / 'events.jsonl')
        frozen = completed(root / 'full448-frozen' / 'events.jsonl')
        free_slots = {'autumn': len(fifo) >= 48, 'winter': len(frozen) >= 24}
        union = dict(base)
        for season in ('autumn', 'winter'):
            tail = root / f'full448-joint-{season}-tail'
            events = tail / 'events.jsonl'
            tail_rows = completed(events)
            for key, row in tail_rows.items():
                if key in union and row != union[key]:
                    raise RuntimeError(f'Joint duplicate mismatch: {key}')
                union[key] = row
            expected = {('joint', season, load, seed) for load, seed in itertools.product(LOADS, SEEDS)}
            if expected <= union.keys() or not free_slots[season]:
                continue
            child = processes.get(season)
            if child is not None and child.poll() is None:
                continue
            if attempts[season] >= 3:
                raise RuntimeError(f'{season} tail recovery attempts exhausted')
            tail.mkdir(parents=True, exist_ok=True)
            append(events, [row for key, row in base.items() if key in expected and key not in tail_rows])
            attempts[season] += 1
            with (root/f'joint-{season}-tail-attempt-{attempts[season]}.log').open('w', encoding='utf-8') as log:
                processes[season] = subprocess.Popen([sys.executable, '-m', 'tiger_ppo.replay_runner', *args.paths,
                    '--output', str(tail), '--modes', 'joint', '--seasons', season, '--loads', *map(str,LOADS),
                    '--seeds', *map(str,SEEDS), '--hours', '24', '--resume', '--cache-proof', str(proof)],
                    stdout=log, stderr=subprocess.STDOUT)
        expected = {('joint', *key) for key in ALL}
        if expected <= union.keys():
            for key, row in union.items():
                reference = fifo[('fifo', *key[1:])]
                for field in ('workload_sha256','energy_sha256','energy_start_index','arrivals'):
                    if row[field]!=reference[field]:
                        raise ValueError(f'Joint tail pairing error: {key}, {field}')
                if not math.isclose(row['gpu_energy_kwh'],reference['gpu_energy_kwh'],rel_tol=1e-8,abs_tol=1e-7):
                    raise ValueError(f'Joint tail GPU energy mismatch: {key}')
            missing = expected - base.keys()
            append(original, [union[key] for key in sorted(missing)])
            print(f'Joint union verified: {len(union)} scenarios; merged {len(missing)} completed tail results', flush=True)
            # The original supervisor will normalize the export from durable events.
            # Stop only the now-redundant primary Joint runner, never a user run or tail.
            stop_original_joint(root)
            return
        print(json.dumps(dict(joint_unique=len(union), primary=len(base), available_cpu=free_slots, attempts=attempts)),flush=True)
        time.sleep(60)

if __name__ == '__main__':
    main()
