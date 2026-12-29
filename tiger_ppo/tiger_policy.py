"""Kubernetes policy hook backed by independently supplied causal measurements."""
from datetime import datetime
import json
from pathlib import Path
import time
import torch
from .k8s_demo import first_feasible, terminal, slots, ORDER
from .online_observation import OnlineJob, observation


def timestamp(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()


class TigerPolicy:
    def __init__(self, loaded, mode, snapshot):
        self.loaded = loaded
        self.model = loaded.select(mode)
        self.mode = mode
        self.snapshot = Path(snapshot)
        self.wait_until = 0.
        self.running_start = lambda name: None

    def __call__(self, jobs, capacity):
        args = self.loaded.args
        if capacity != args.capacity_gpus:
            raise ValueError('Live capacity must equal trained GPU capacity; CPU logical-slot demo is incompatible')
        feasible, free = first_feasible(jobs, capacity)
        if feasible is None:
            return None, free
        now = time.time()
        data = json.loads(self.snapshot.read_text(encoding='utf-8'))
        measured = timestamp(data['observed_at'])
        if not 0 <= now - measured <= args.slot_seconds:
            raise ValueError('Measurement snapshot is stale or future-dated')
        live = []
        for job in sorted(jobs, key=lambda j: int(j['metadata']['annotations'][ORDER])):
            if terminal(job):
                continue
            name = job['metadata']['name']
            state = data['jobs'][name]
            admitted = not job['spec'].get('suspend', False)
            created = timestamp(job['metadata']['creationTimestamp'])
            started = self.running_start(name) if admitted else None
            # Pending reservations count as active for planning, with age zero until a container starts.
            age = max(0., (measured - timestamp(started)) / 60) if admitted and started else 0.
            live.append(OnlineJob(name, state['family'], state['model'], slots(job),
                                  max(0., (measured - created) / 60), admitted, age,
                                  tuple(state.get('power_watts', []))))
        obs = observation(live, self.loaded.metadata, self.model.bank, args,
                          data['pv_history_watts'], data['daily_prices_usd_kwh'], data['day_minutes'],
                          data['pv_scale_watts'], data['price_scale_usd_kwh'], int(measured / args.slot_seconds))
        if not obs['action_mask'][-1]:
            return obs['action_ids'][0], free
        if now < self.wait_until:
            return None, free
        with torch.inference_mode():
            logits = self.model(obs, self.mode)['logits']
            if not torch.isfinite(logits).all():
                raise ValueError('Invalid policy logits')
            index = int(logits.argmax())
        if not obs['action_mask'][index]:
            raise ValueError('Model selected masked action')
        action = obs['action_ids'][index]
        if action is None:
            self.wait_until = now + args.slot_seconds
        return action, free
