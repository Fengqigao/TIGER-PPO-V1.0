from pathlib import Path
import json, subprocess, sys, uuid, re, os

def historical_paths():
    root = next((parent for parent in Path(__file__).resolve().parents
                 if (parent / 'Green computing').is_dir() and (parent / 'Dataset').is_dir()),
                Path.cwd())
    original = root / 'Green computing'
    dataset = root / 'Dataset'
    paths=[original/'results/joint448_resume60_rl1/joint_checkpoint.pt',original/'data/joint_success_448_v1',dataset/'2024 dallas sun/702800_32.77_-96.78_2024.csv',dataset/'Eletricity Prices/ercot_2024_LZ_NORTH_seasonal_prices_final/seasonal_price_profiles_48.csv']
    keys = ('TIGER_CHECKPOINT', 'TIGER_DATASET', 'TIGER_PV_CSV', 'TIGER_PRICE_CSV')
    paths = [Path(os.environ.get(key, default)).expanduser().resolve() for key, default in zip(keys, paths)]
    missing = [key for key, path in zip(keys, paths) if not path.exists()]
    if missing: raise ValueError('Configure historical data paths: ' + ', '.join(missing))
    return paths


class ReplayAPI:
    def __init__(self, output):
        self.output=Path(output).resolve(); self.process=None; self.selected='full448-validated' if (self.output/'full448-validated'/'events.jsonl').exists() else 'full448-new'
    def start(self,payload):
        modes=payload.get('modes',[]); seasons=payload.get('seasons',[]); loads=payload.get('loads',[]); seeds=payload.get('seeds',[]); hours=float(payload.get('hours',24))
        if not modes or not set(modes)<= {'fifo','cost_only','frozen','joint'} or not seasons or not set(seasons)<= {'spring','summer','autumn','winter'} or not loads or any(not 0<float(x)<=1 for x in loads) or not seeds or not 0<hours<=24: raise ValueError('Invalid replay settings')
        if self.process and self.process.poll() is None: raise RuntimeError('Replay already running')
        paths = historical_paths()
        self.selected='replay-'+uuid.uuid4().hex[:8]; target=self.output/self.selected
        cmd=[sys.executable,'-m','tiger_ppo.replay_runner',*map(str,paths),'--output',str(target),'--hours',str(hours),'--modes',*modes,'--seasons',*seasons,'--loads',*map(str,loads),'--seeds',*map(str,seeds)]
        self.process=subprocess.Popen(cmd); return {'run':self.selected}
    def state(self, selected=None, scenario=None):
        runs = sorted(p.parent.name for p in self.output.glob('*/events.jsonl'))
        if self.process and self.process.poll() is None and self.selected not in runs:
            runs.append(self.selected)
        selected = selected or (self.selected if self.selected in runs or not runs else runs[0])
        if not re.fullmatch(r"[a-zA-Z0-9-]+",selected): raise ValueError("Invalid run")
        path=self.output/selected/'events.jsonl'; events=[]
        if path.exists():
            for line in path.read_text(encoding='utf-8').splitlines():
                try: events.append(json.loads(line))
                except ValueError: pass
        def key(event):
            return '|'.join(str(event.get(field, '')) for field in ('policy', 'season', 'load', 'seed'))
        scenarios = list(dict.fromkeys(key(e) for e in events if e['event'] == 'scenario'))
        visible = [event for event in events if key(event) == scenario] if scenario in scenarios else events
        return {'run': selected, 'runs': runs, 'scenarios': scenarios, 'events': visible[-100:],
                'results': [x for x in events if x['event'] == 'result'],
                'samples': [e for e in visible if e['event'] == 'sample'][-120:],
                'latest_sample': next((e for e in reversed(visible) if e['event'] == 'sample'), None),
                'finished': bool(events and events[-1]['event'] == 'finished')}
