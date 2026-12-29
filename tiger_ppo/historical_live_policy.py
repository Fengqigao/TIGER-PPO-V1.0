"""Run trained admission policies against KWOK jobs and causal historical energy."""
import json
import math
import time

import numpy as np
import torch

from .k8s_demo import first_feasible, terminal, slots, ORDER
from .online_observation import OnlineJob, observation
from .tiger_policy import timestamp

CLOCK_RATE = 60


class HistoricalLivePolicy:
    def __init__(self, loaded, mode, client, emit, season='spring'):
        self.loaded = loaded
        self.mode = mode
        self.model = loaded.select(mode)
        self.client = client
        self.emit = emit
        self.energy = loaded.energies[season]
        self.season = season
        self.started = time.time()
        self.wait_until = 0.
        args = loaded.args
        lo, hi = self.energy.blocks['test']
        # Start at noon on the first complete held-out day with causal lookback.
        per_day = int(86400 / self.energy.interval)
        self.start = math.ceil((lo + args.energy_lookback - 1) / per_day) * per_day + per_day // 2
        if self.start + per_day >= hi:
            raise ValueError('Insufficient held-out historical energy window')

    def __call__(self, jobs, capacity):
        args = self.loaded.args
        if capacity != args.capacity_gpus:
            raise ValueError('Capacity does not match the checkpoint')
        feasible, free = first_feasible(jobs, capacity)
        if feasible is None:
            return None, free
        now = time.time()
        seconds = (now - self.started) * CLOCK_RATE
        energy = self.energy
        coordinate = self.start + seconds / energy.interval
        index = int(coordinate)
        _, hi = energy.blocks['test']
        if index >= hi:
            raise ValueError('Historical energy window exhausted')
        day = int(coordinate * energy.interval // 86400) * 86400
        prices = energy.values(0, day + np.arange(48) * 1800)[1]
        history = energy.pv[index-args.energy_lookback+1:index+1]
        live = []
        for job in sorted(jobs, key=lambda j: int(j['metadata']['annotations'][ORDER])):
            if terminal(job):
                continue
            name = job['metadata']['name']
            admitted = not job['spec'].get('suspend', False)
            started = self.client.running_start(name) if admitted else None
            age = max(0., (now - timestamp(started)) * CLOCK_RATE / 60) if started else 0.
            # Custom workloads do not supply measured power or verified model metadata.
            live.append(OnlineJob(name, 'unknown', 'unknown', slots(job),
                                  max(0., (now - timestamp(job['metadata']['creationTimestamp'])) * CLOCK_RATE / 60), admitted, age))
        obs = observation(live, self.loaded.metadata, self.model.bank, args, history, prices,
                          coordinate * energy.interval % 86400 / 60, energy.scale, energy.price_scale,
                          int(seconds / args.slot_seconds))
        if not obs['action_mask'][-1]:
            action = obs['action_ids'][0]
            reason = 'sla_guard'
        elif now < self.wait_until:
            return None, free
        else:
            with torch.inference_mode():
                logits = self.model(obs, self.mode)['logits']
                if not torch.isfinite(logits).all():
                    raise ValueError('Invalid policy logits')
                idx = int(logits.argmax())
            if not obs['action_mask'][idx]:
                raise ValueError('Model selected masked action')
            action = obs['action_ids'][idx]
            reason = 'model_inference'
        if action is None:
            self.wait_until = now + args.slot_seconds / CLOCK_RATE
        self.emit(json.dumps(dict(event='policy_decision', policy=self.mode, action=action or 'wait',
                                   reason=reason, free_slots=free, historical_season=self.season,
                                   simulation_minute=seconds / 60)))
        return action, free
