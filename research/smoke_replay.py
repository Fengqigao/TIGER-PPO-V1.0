"""Optional synthetic input check of the original research model, not evaluation.

Run from the project root after: python -m pip install -e ".[research]"
Then: python -m research.smoke_replay
No real traces, trained weights, or claimed model accuracy.
"""
from types import SimpleNamespace
import json
import numpy as np
import torch

from scheduler_modules.joint_data import Job, Metadata
from scheduler_modules.joint_env import JointEnv
from scheduler_modules.joint_model import HistoryBank, JointScheduler
from scheduler_modules.joint_train import rollout


class SyntheticEnergy:
    interval = 1800
    scale = 400.0
    price_scale = 0.1
    price = np.full(48 * 5, 0.1, dtype=np.float32)

    def values(self, start, seconds):
        shape = np.asarray(seconds).shape
        return np.full(shape, 180., dtype=np.float32), np.full(shape, 0.1, dtype=np.float32)

    def observation(self, start, seconds, lookback, offsets):
        phase = (start * self.interval + seconds) / 86400 * 2 * np.pi
        future = phase + np.asarray(offsets) / 86400 * 2 * np.pi
        return {"pv_history": np.full(lookback, .45, np.float32),
                "calendar": np.array([np.sin(phase), np.cos(phase)], np.float32),
                "future_calendar": np.stack([np.sin(future), np.cos(future)], -1).astype(np.float32),
                "prices": np.full(len(offsets), .1, np.float32),
                "pv_scale": self.scale, "price_scale": self.price_scale}


def synthetic_job(name, gpus, duration, per_gpu_w):
    bins = 64
    power = np.full(bins, gpus * per_gpu_w, np.float32)
    history = np.ones((bins, gpus, 9), np.float32)
    history[:, :, 1] = per_gpu_w / 350
    return Job(name, "demo", "synthetic", gpus, duration, 0., power, gpu_history=history)


def main():
    torch.manual_seed(1)
    torch.set_num_threads(1)
    args = SimpleNamespace(capacity_gpus=4, slot_seconds=60, episode_hours=1,
        drain_hours=1, forecast_steps=6, forecast_step_minutes=5,
        cost_step_minutes=5, planning_hours=.5, max_wait_minutes=8,
        sla_guard_minutes=2, max_candidates=4, telemetry_steps=4,
        energy_lookback=8, delay_weight=.25, profile_bins=64, peers=2,
        hidden=16, history_neighbors=2, sla_lambda_init=0., risk_weight=.1,
        prior_strength=1., residual_bound=1.)
    history = [synthetic_job("h1", 1, 180, 140), synthetic_job("h2", 1, 240, 150),
               synthetic_job("h3", 2, 120, 160), synthetic_job("h4", 2, 180, 170)]
    metadata = Metadata(history)
    bank = HistoryBank(history, metadata, args.profile_bins, args.peers)
    model = JointScheduler(bank, metadata.dim, args, np.full(48, .45, np.float32)).eval()
    jobs = [(0, synthetic_job("test-a", 2, 180, 155)),
            (0, synthetic_job("test-b", 1, 120, 145)),
            (1, synthetic_job("test-c", 2, 180, 165))]
    for mode in ("fifo", "cost_only", "joint"):
        env = JointEnv(jobs, metadata, bank, SyntheticEnergy(), 48, args, 1)
        with torch.no_grad():
            metrics, _ = rollout(model, env, mode)
        assert metrics["all_completed"], f"{mode}: incomplete synthetic test"
        print(json.dumps({"mode": mode, "synthetic_untrained": True, **metrics}))


if __name__ == "__main__":
    main()
