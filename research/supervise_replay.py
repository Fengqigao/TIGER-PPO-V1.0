"""Supervise the three paired experiment shards and recover unfinished scenarios."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import subprocess
import sys
import time

from tiger_ppo.replay_runner import KEYS, LOADS, SEASONS, SEEDS, read_completed, save_results
from research.finalize_replay import validate, stats

SHARDS = {'full448-new': ('fifo', 'cost_only'), 'full448-frozen': ('frozen',), 'full448-joint': ('joint',)}


def workers():
    command = "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object {$_.CommandLine -match ' -m tiger_ppo.replay_runner '} | Select-Object ProcessId,ParentProcessId,CommandLine) | ConvertTo-Json -Compress"
    result = subprocess.run(['powershell.exe', '-NoProfile', '-Command', command], capture_output=True,
                            text=True, encoding='utf-8', errors='replace', check=True, timeout=30)
    if not result.stdout.strip():
        return []
    rows = json.loads(result.stdout)
    return rows if isinstance(rows, list) else [rows]


def matching_processes(rows, name):
    return [row for row in rows if f'outputs\\{name}' in row['CommandLine'] or f'outputs/{name}' in row['CommandLine']]


def stop_redundant(rows):
    # A full original runner would start the separately running frozen shard.
    # Stop its worker only after all FIFO and cost-only results are durable.
    ids = {row['ProcessId'] for row in rows}
    children = [row for row in rows if row['ParentProcessId'] in ids]
    for row in children or rows:
        subprocess.run(['powershell.exe', '-NoProfile', '-Command',
                        f'$p=Get-CimInstance Win32_Process -Filter "ProcessId={row["ProcessId"]}"; '
                        'if($p -and $p.CommandLine -match " -m tiger_ppo.replay_runner " -and '
                        '$p.CommandLine -match "outputs[\\\\/]full448-new") { Stop-Process -Id $p.ProcessId -ErrorAction Stop }'],
                       check=True, timeout=30)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('paths', nargs=4)
    p.add_argument('--interval', type=float, default=60)
    p.add_argument('--output', type=Path, default=Path('outputs'))
    args = p.parse_args()
    root = args.output.resolve()
    final = root / 'full448-validated'
    status_path = root / 'full448-supervisor.json'
    attempts = {name: 0 for name in SHARDS}
    children = {}
    while True:
        counts, errors = {}, []
        try:
            running = workers()
            for name, modes in SHARDS.items():
                path = root / name
                completed = read_completed(path)
                expected = set(itertools.product(modes, SEASONS, LOADS, SEEDS))
                missing = expected - completed.keys()
                processes = matching_processes(running, name)
                counts[name] = dict(complete=len(expected)-len(missing), expected=len(expected),
                                    processes=[row['ProcessId'] for row in processes], recoveries=attempts[name])
                if not missing:
                    if name == 'full448-new' and processes:
                        stop_redundant(processes)
                    if processes:
                        continue
                    # Normalize result export from durable events after process exit.
                    save_results(path, [completed[key] for key in sorted(expected)])
                elif not processes and not (name in children and children[name].poll() is None):
                    if attempts[name] >= 3:
                        errors.append(f'{name}: three recovery attempts exhausted')
                        continue
                    attempts[name] += 1
                    log = (root / f'{name}-recovery-{attempts[name]}.log').open('w', encoding='utf-8')
                    cmd = [sys.executable, '-m', 'tiger_ppo.replay_runner', *args.paths, '--output', str(path),
                           '--modes', *modes, '--seasons', *SEASONS, '--loads', *map(str, LOADS),
                           '--seeds', *map(str, SEEDS), '--hours', '24', '--resume']
                    proof = root / "history-cache-verification.json"
                    if proof.exists():
                        evidence = json.loads(proof.read_text(encoding="utf-8"))
                        if {row["policy"] for row in evidence if row.get("matched")} == {"cost_only", "frozen", "joint"}:
                            cmd += ["--cache-proof", str(proof)]
                    try:
                        children[name] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                    finally:
                        log.close()
        except Exception as exc:
            errors.append(str(exc))
        status = dict(updated=datetime.now(timezone.utc).isoformat(), shards=counts, errors=errors,
                      completed=sum(row['complete'] for row in counts.values()), expected=96)
        status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
        print(json.dumps(status), flush=True)
        if status['completed'] == 96 and not errors:
            # Wait until any redundant original process has exited before consolidation.
            if any(row['processes'] for row in counts.values()):
                time.sleep(args.interval)
                continue
            data = validate([root / name for name in SHARDS])
            summary, paired = stats(data)
            final.mkdir(exist_ok=False)
            data.to_csv(final / 'results.csv', index=False)
            data.to_json(final / 'results.json', orient='records', indent=2)
            summary.to_csv(final / 'summary.csv', index=False)
            summary.to_json(final / 'summary.json', orient='records', indent=2)
            paired.to_csv(final / 'paired.csv', index=False)
            audit = dict(validated=True, capacity=448, policy_runs=len(data), paired_scenarios=24,
                         jobs=int(data.completed.sum()), matched_workload_and_energy=True,
                         all_completed=True, bootstrap_repetitions=10000, bootstrap_seed=448)
            (final / 'validation.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
            print(json.dumps(audit), flush=True)
            return
        if errors and any(attempts[n] >= 3 and counts.get(n, {}).get('complete',0) < len(SHARDS[n])*24 for n in SHARDS):
            raise RuntimeError('; '.join(errors))
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
