"""Rebuild the original model from verified, restricted checkpoint inputs."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from whole_job_gnn_rl import source_fingerprint, make_env
from scheduler_modules.joint_data import load_job_dataset, split_jobs, Metadata, Energy
from scheduler_modules.joint_model import HistoryBank, JointScheduler


class LoadedPolicy:
    def __init__(self, checkpoint, dataset, pv_csv, price_csv):
        self.payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config = self.payload['config']
        if config['code_sha256'] != source_fingerprint():
            raise ValueError('Checkpoint source fingerprint mismatch')
        self.args = args = SimpleNamespace(**config)
        args.job_dataset = Path(dataset)
        args.pv_csv = Path(pv_csv)
        args.price_profile_csv = Path(price_csv)
        args.device = 'cpu'
        torch.set_num_threads(args.threads)
        jobs, provenance = load_job_dataset(args.job_dataset, args)
        for key in ('schema', 'processing', 'metrics_sha256', 'raw_inventory_sha256', 'dataset_manifest_sha256'):
            if provenance.get(key) != config['input_data'].get(key):
                raise ValueError(f'Dataset mismatch: {key}')
        self.splits = split_jobs(jobs, args.job_split, args.split_mode, args.split_seed,
                                 args.unseen_models, args.history_limit_per_model_gpu)
        if {s: [j.template_id for j in js] for s, js in self.splits.items()} != self.payload['job_ids']:
            raise ValueError('Checkpoint job partitions mismatch')
        self.metadata = Metadata(self.splits['history'] + self.splits['train'], args.metadata_mode)
        self.bank = HistoryBank(self.splits['history'], self.metadata, args.profile_bins, args.peers)
        self.energies = {s: Energy(args, s) for s in args.seasons}
        baseline = []
        for season, energy in self.energies.items():
            expected = config['season_energy_splits'][season]
            if energy.fingerprint != expected['sha256'] or {k: list(v) for k, v in energy.blocks.items()} != {k: list(v) for k, v in expected['blocks'].items()}:
                raise ValueError(f'Energy provenance mismatch: {season}')
            x = energy.pv[:energy.blocks['train'][1]] / energy.scale
            baseline.append([np.mean(x[np.arange(len(x)) % 48 == i]) for i in range(48)])
        self.model = JointScheduler(self.bank, self.metadata.dim, args, np.mean(baseline, axis=0))
        self.reference = float(np.mean([j.gpus*j.duration/3600 for j in self.splits['train']]))
        self.bank_buffers = {k: v.clone() for k, v in self.bank.state_dict().items()}

    def select(self, mode):
        state = self.payload['policies'][mode]
        for key, value in self.bank_buffers.items():
            if not torch.equal(state['bank.' + key], value):
                raise ValueError(f'Historical bank mismatch: {key}')
        self.model.load_state_dict(state, strict=True)
        return self.model.eval().requires_grad_(False)

    def replay(self, season, hours, load, seed):
        return make_env(self.splits['test'], self.reference, self.energies[season], 'test', hours,
                        load, seed, self.metadata, self.model, self.args)
