"""Local, loopback-only web console for a single TIGER-PPO demo controller."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
import secrets
import subprocess
import threading
from urllib.parse import urlsplit, parse_qs
import uuid

from .k8s_demo import (Kubectl, Workload, validate_workload, terminal, slots,
                       dispatch, first_feasible, RUN_LABEL, ORDER, LABEL)

from .replay_api import ReplayAPI, historical_paths
from .virtual_k8s import CAPACITY, NODE_COUNT, NODE_LABEL, make_gpu_job, topology

POLICIES = ('fifo', 'cost_only', 'frozen', 'joint')
ROOT = Path(__file__).parent / 'web'
PRESET = [dict(name='resnet-demo', slots=128, seconds=20), dict(name='unet-demo', slots=192, seconds=15),
          dict(name='vgg-demo', slots=64, seconds=12), dict(name='gnn-demo', slots=128, seconds=10)]


def now():
    return datetime.now(timezone.utc).isoformat()


def job_record(job, pods):
    md, spec, status = job['metadata'], job['spec'], job.get('status', {})
    associated = [p for p in pods if p['metadata'].get('labels', {}).get('batch.kubernetes.io/job-name') == md['name']]
    phases = [p.get('status', {}).get('phase') for p in associated]
    state = terminal(job) or ('Queued' if spec.get('suspend', False) else 'Running' if 'Running' in phases else 'Pending')
    return dict(name=md['name'], run=md['labels'][RUN_LABEL], slots=slots(job),
                order=int(md['annotations'][ORDER]), state=state, created=md.get('creationTimestamp'),
                started=status.get('startTime'), finished=status.get('completionTime') or next((c.get('lastTransitionTime') for c in status.get('conditions', []) if c.get('type') == 'Failed' and c.get('status') == 'True'), None),
                nodes=sorted({p.get('spec', {}).get('nodeName') for p in associated if p.get('spec', {}).get('nodeName')}),
                pods=[dict(name=p['metadata']['name'], phase=p.get('status', {}).get('phase')) for p in associated])


def read_prices(path):
    if path is None:
        return []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return [dict(hour=float(r["Hour"]), **{season: float(r[season.title()+"_Typical"])/1000 for season in ("spring", "summer", "autumn", "winter")}) for r in csv.DictReader(stream)]


def historical_results(directory, prices=None):
    if directory is None:
        return {'available': False, 'rows': [], 'forecast': [], 'energy': []}
    directory = Path(directory)
    try:
        with (directory / 'summary.csv').open(encoding='utf-8-sig', newline='') as stream:
            rows = [dict(policy=r['policy'], season=r['season'], load=float(r['load']), episodes=int(r['episodes']),
                         cost=float(r['mean_cost']), wait=float(r['mean_wait_minutes']), sla=float(r['mean_sla_rate'])) for r in csv.DictReader(stream)]
        with (directory / 'forecast_audit.csv').open(encoding='utf-8-sig', newline='') as stream:
            forecasts = [dict(policy=r['policy'], season=r['season'], pv_mae=float(r['pv_mae_W']), coverage=float(r['pv_coverage'])) for r in csv.DictReader(stream)]
        with (directory / 'evaluation.csv').open(encoding='utf-8-sig', newline='') as stream:
            energy = [dict(policy=r['policy'], season=r['season'], load=float(r['load']), gpu=float(r['gpu_energy_kwh']),
                           grid=float(r['grid_energy_kwh']), pv=float(r['pv_used_kwh'])) for r in csv.DictReader(stream)]
        return {'available': True, 'rows': rows, 'forecast': forecasts, 'energy': energy, 'prices': read_prices(prices),
                'source': directory.name, 'evaluations': len(energy)}
    except (OSError, ValueError, KeyError) as exc:
        return {'available': False, 'error': str(exc), 'rows': [], 'forecast': [], 'energy': []}


def validated_results(directory, prices=None, require_validation=True):
    directory = Path(directory)
    unavailable = dict(available=False, rows=[], energy=[], forecast=[], statistics=[], prices=[])
    try:
        raw = json.loads((directory / 'results.json').read_text(encoding='utf-8'))
        validation, statistics = {}, []
        if require_validation:
            validation = json.loads((directory / 'validation.json').read_text(encoding='utf-8'))
            if not validation['validated'] or not validation['all_completed'] or len(raw) != validation['policy_runs']:
                raise ValueError('Validated benchmark is incomplete')
            with (directory / 'seed_block_statistics.csv').open(encoding='utf-8') as stream:
                statistics = list(csv.DictReader(stream))
        samples = {}
        with (directory / 'events.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event['event'] == 'sample':
                    key = tuple(event[k] for k in ('policy', 'season', 'load', 'seed'))
                    samples.setdefault(key, {})[event['minute']] = event
        forecasts = []
        for (policy, season, load, seed), series in samples.items():
            error_sum, matches = 0., 0
            for minute, sample in series.items():
                for horizon, quantiles in zip(sample['horizon_minutes'], sample['forecast']):
                    actual = series.get(minute + horizon)
                    if horizon in (30, 60, 90, 120) and actual:
                        error_sum += abs(quantiles[1] - actual['pv_w'])
                        matches += 1
            if matches:
                forecasts.append(dict(policy=policy, season=season, load=load, seed=seed, error_sum=error_sum, matches=matches))
        rows = [dict(policy=r['policy'], season=r['season'], load=r['load'], seed=r['seed'], cost=r['electricity_cost_usd'],
                     wait=r['mean_wait_minutes'], sla=100*r['sla_violation_rate'], completed=r['completed'],
                     gpu=r['gpu_energy_kwh'], grid=r['grid_energy_kwh'], pv=r['pv_used_kwh']) for r in raw]
        try:
            tariffs = read_prices(prices)
        except (OSError, ValueError, KeyError):
            tariffs = []
        return dict(available=True, rows=rows, energy=rows, forecast=forecasts, statistics=statistics, prices=tariffs,
                    raw=raw, source='Validated benchmark' if require_validation else 'Current experiment', evaluations=len(rows), validation=validation)
    except (OSError, ValueError, KeyError) as exc:
        return dict(unavailable, error=str(exc))


class Console:
    def __init__(self, client, output, results=None, prices=None):
        self.client = client
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.replay = ReplayAPI(self.output)
        self.prices = prices
        self.research = validated_results(self.output / "full448-validated", prices)
        self.lock = threading.RLock()
        self.active = None
        self.loaded_policy = None
        event_file = self.output / "web-events.jsonl"
        self.events = []
        if event_file.exists():
            for line in event_file.read_text(encoding="utf-8").splitlines()[-200:]:
                try:
                    self.events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        if self.events:
            latest = self.events[-1]
            if latest["event"] in ("finished", "error"):
                self.active = dict(run=latest["run"], status="complete" if latest["event"] == "finished" and not latest.get("failed") else "failed", finished=latest["timestamp"], policy=latest.get("policy", "fifo"))
        self.token = secrets.token_urlsafe(24)

    def emit(self, line, run):
        event = {'policy': self.active.get('policy', 'fifo') if self.active else 'fifo', **json.loads(line), 'timestamp': now(), 'run': run}
        with self.lock:
            self.events.append(event)
            self.events = self.events[-200:]
            with (self.output / 'web-events.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(event, ensure_ascii=False) + '\n')

    def snapshot(self):
        with self.lock:
            active = dict(self.active) if self.active else None
            events = list(self.events)
        try:
            jobs = self.client.all_jobs()
            all_pods = json.loads(self.client.call('get', 'pods', '-A', '-o', 'json'))['items']
            pods = [p for p in all_pods if p['metadata'].get('namespace') == 'tiger-ppo-demo']
            nodes = json.loads(self.client.call('get', 'nodes', '-o', 'json'))['items']
            rows = sorted((job_record(j, pods) for j in jobs), key=lambda j: (j['created'] or '', j['order']), reverse=True)
            reserved = sum(slots(j) for j in jobs if not terminal(j) and not j['spec'].get('suspend', False))
            node_rows = [dict(name=n['metadata']['name'], ready=any(c['type']=='Ready' and c['status']=='True' for c in n['status']['conditions']),
                              role='control-plane' if 'node-role.kubernetes.io/control-plane' in n['metadata'].get('labels', {}) else 'worker',
                              version=n['status']['nodeInfo']['kubeletVersion'], cpu=n['status']['capacity']['cpu'],
                              memory=n['status']['capacity']['memory'], gpu=int(n['status']['capacity'].get('nvidia.com/gpu', '0'))) for n in nodes]
            sim_nodes, allocations = topology(nodes, all_pods)
            capacity = sum(n['capacity'] for n in sim_nodes)
            allocated = sum(n['used'] for n in sim_nodes)
            pool_ready = len(sim_nodes) == NODE_COUNT and capacity == CAPACITY and all(n['ready'] for n in sim_nodes)
            for row in rows:
                row['simulated_nodes'] = allocations.get(row['name'], {})
            counts = {state: sum(j['state']==state for j in rows) for state in ('Queued','Pending','Running','Complete','Failed')}
            return dict(connected=True, timestamp=now(), capacity=capacity, reserved=reserved, allocated=allocated, counts=counts, nodes=node_rows,
                        jobs=rows, simulated_nodes=sim_nodes, controller=active, events=events, can_submit=pool_ready and not any(not terminal(j) for j in jobs) and not(active and active['status']=='running'))
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            return dict(connected=False, timestamp=now(), error=str(exc), capacity=CAPACITY, reserved=None, counts={}, nodes=[], simulated_nodes=[], jobs=[], controller=active, events=events, can_submit=False)

    def submit(self, payload):
        if not isinstance(payload, dict) or payload.get('policy') not in POLICIES:
            raise ValueError('Select a supported scheduling policy.')
        raw = payload.get('jobs')
        if not isinstance(raw, list) or len(raw) > 16 or not all(isinstance(row, dict) and set(row) == {'name','slots','seconds'} for row in raw):
            raise ValueError('Enter 1–16 jobs with a name, slots and duration in seconds.')
        workloads = validate_workload(raw, CAPACITY)
        mode = payload['policy']
        with self.lock:
            if self.active and self.active['status'] == 'running':
                raise RuntimeError('A controller is already running. Wait for it to finish.')
            if any(not terminal(j) for j in self.client.all_jobs()):
                raise RuntimeError('The cluster has unfinished jobs. Wait or inspect existing jobs.')
            if not self.snapshot()['can_submit']:
                raise RuntimeError('The 56-node virtual GPU pool is not ready')
            run = f'web-{uuid.uuid4().hex[:8]}'
            policy = first_feasible
            if mode != 'fifo':
                from .policy_loader import LoadedPolicy
                from .historical_live_policy import HistoricalLivePolicy
                if self.loaded_policy is None:
                    self.loaded_policy = LoadedPolicy(*historical_paths())
                policy = HistoricalLivePolicy(self.loaded_policy, mode, self.client, lambda line: self.emit(line, run))
            self.active = dict(run=run, status='running', started=now(), policy=mode)
            try:
                self.client.create([make_gpu_job(w, i, run, 'tiger-ppo-demo') for i, w in enumerate(workloads)])
            except Exception:
                self.active['status'] = 'failed'
                raise
            self.emit(json.dumps(dict(event='queued', jobs=len(workloads), capacity=CAPACITY)), run)
            threading.Thread(target=self._dispatch, args=(run, len(workloads), max(600, sum(w.seconds for w in workloads)+len(workloads)*240+120), policy), daemon=True).start()
            return dict(run=run, jobs=len(workloads))

    def _dispatch(self, run, count, timeout, policy=first_feasible):
        try:
            result = dispatch(self.client, run, CAPACITY, count, timeout, emit=lambda line: self.emit(line, run), policy=policy)
            status = 'complete' if result == 0 else 'failed'
        except Exception as exc:
            self.emit(json.dumps(dict(event='error', message=str(exc))), run)
            status = 'failed'
        with self.lock:
            self.active.update(status=status, finished=now())

    def logs(self, name):
        if not re.fullmatch(r'[a-z0-9-]{1,63}', name):
            raise ValueError('Invalid Job name')
        job = next((j for j in self.client.all_jobs() if j['metadata']['name'] == name), None)
        if job is None:
            raise ValueError('Job is outside this demo')
        if NODE_LABEL in job['spec']['template']['spec'].get('nodeSelector', {}):
            pods = json.loads(self.client.call('get', 'pods', '-l', f'batch.kubernetes.io/job-name={name}', '-o', 'json'))['items']
            return 'KWOK simulated execution (Kubernetes Pod status)\n' + '\n'.join(f"{p['metadata']['name']}  {p['spec'].get('nodeName', 'Unbound')}  {p.get('status', {}).get('phase', 'Pending')}" for p in pods)
        return self.client.call('logs', f'job/{name}', '--all-containers=true', '--tail=100')


def handler_for(console):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_json(self, payload, status=200):
            data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def local_host(self):
            return self.headers.get("Host") in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}

        def do_GET(self):
            if not self.local_host():
                self.send_json({"error": "Local console only"}, 403)
                return
            url = urlsplit(self.path)
            try:
                if url.path == '/api/state':
                    self.send_json(console.snapshot())
                elif url.path == '/api/config':
                    self.send_json(dict(token=console.token, preset=PRESET, policies=POLICIES, context='kind-tiger-ppo', namespace='tiger-ppo-demo'))
                elif url.path == '/api/replay':
                    self.send_json(console.replay.state(parse_qs(url.query).get("run", [None])[0], parse_qs(url.query).get("scenario", [None])[0]))
                elif url.path == '/api/research':
                    run = parse_qs(url.query).get('run', ['full448-validated'])[0]
                    if run == 'full448-validated':
                        self.send_json(console.research)
                    elif re.fullmatch(r'replay-[0-9a-f]{8}', run):
                        self.send_json(validated_results(console.output / run, console.prices, require_validation=False))
                    else:
                        raise ValueError('Invalid analysis run')
                elif url.path == '/api/logs':
                    self.send_json(dict(logs=console.logs(parse_qs(url.query).get('job', [''])[0])))
                elif url.path in ('/', '/index.html', '/style.css', '/app.js'):
                    path = ROOT / ('index.html' if url.path == '/' else url.path[1:])
                    data = path.read_bytes()
                    self.send_response(200)
                    self.send_header('Content-Type', (mimetypes.guess_type(path.name)[0] or 'text/plain')+'; charset=utf-8')
                    self.send_header('Content-Length', str(len(data)))
                    self.send_header('Cache-Control', 'no-cache')
                    self.send_header('Content-Security-Policy', "default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'")
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.send_json({'error': 'Not found'}, 404)
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                self.send_json({'error': str(exc)}, 400)

        def do_POST(self):
            if not self.local_host():
                self.send_json({"error": "Local console only"}, 403)
                return
            if self.path not in ('/api/runs', '/api/replay'):
                self.send_json({'error': 'Not found'}, 404)
                return
            if not secrets.compare_digest(self.headers.get('X-Tiger-Token', ''), console.token) or self.headers.get('Content-Type') != 'application/json':
                self.send_json({'error': 'Invalid console request'}, 403)
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 32768:
                    raise ValueError('Invalid request size')
                payload = json.loads(self.rfile.read(length))
                self.send_json(console.replay.start(payload) if self.path == "/api/replay" else console.submit(payload), 202)
            except (ValueError, TypeError, KeyError) as exc:
                self.send_json({'error': str(exc)}, 400)
            except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
                self.send_json({'error': str(exc)}, 409)
    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--results', type=Path)
    p.add_argument('--prices', type=Path, help='Historical 48-step seasonal typical tariff CSV')
    p.add_argument('--output', type=Path, default=Path('outputs'))
    args = p.parse_args()
    client = Kubectl('kind-tiger-ppo', 'tiger-ppo-demo')
    console = Console(client, args.output, args.results, args.prices)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(console))
    print(f'TIGER-PPO console: http://127.0.0.1:{args.port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
