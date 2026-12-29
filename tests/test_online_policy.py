import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np
import torch
from research.smoke_replay import synthetic_job
from scheduler_modules.joint_data import Metadata
from scheduler_modules.joint_model import HistoryBank
from tiger_ppo.online_observation import OnlineJob, observation
from tiger_ppo.policy_loader import LoadedPolicy
from tiger_ppo.tiger_policy import TigerPolicy
from tiger_ppo.k8s_demo import make_job, Workload


class OnlineTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(capacity_gpus=4, profile_bins=64, peers=2, max_wait_minutes=8,
            sla_guard_minutes=2, max_candidates=4, telemetry_steps=4, energy_lookback=8,
            forecast_steps=6, forecast_step_minutes=5, cost_step_minutes=5, planning_hours=.5, slot_seconds=60)
        history = [synthetic_job('h1', 1, 180, 140), synthetic_job('h2', 2, 240, 150)]
        self.metadata = Metadata(history)
        self.bank = HistoryBank(history, self.metadata, 64, 2)

    def observe(self, jobs):
        return observation(jobs, self.metadata, self.bank, self.args, [180.]*8, [.1]*48, 0, 400., .1, 0)

    def test_checkpoint_source_mismatch_fails_closed(self):
        with patch("tiger_ppo.policy_loader.torch.load", return_value={"config": {"code_sha256": "wrong"}}) as load:
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                LoadedPolicy("checkpoint.pt", "dataset", "pv.csv", "price.csv")
            load.assert_called_once_with("checkpoint.pt", map_location="cpu", weights_only=True)

    def test_causal_schema_and_pending_capacity(self):
        obs = self.observe([OnlineJob('big', 'demo', 'synthetic', 3, 1),
                            OnlineJob('small', 'demo', 'synthetic', 1, 1),
                            OnlineJob('pending', 'demo', 'synthetic', 2, 0, True)])
        self.assertEqual(obs['action_ids'], ['small', None])
        self.assertEqual(obs['candidate_rows'], [1])
        self.assertEqual(obs['context'][0], .5)
        self.assertFalse(obs['telemetry'].any())
        self.assertEqual(obs['elapsed_minutes'][-1], 0)

    def test_sla_and_telemetry(self):
        obs = self.observe([OnlineJob('normal', 'demo', 'synthetic', 1, 2),
                            OnlineJob('urgent', 'demo', 'synthetic', 1, 6),
                            OnlineJob('running', 'demo', 'synthetic', 2, 0, True, 3, (200., None, 350.))])
        self.assertEqual(obs['action_ids'], ['urgent', None])
        self.assertEqual(obs['action_mask'].tolist(), [True, False])
        self.assertEqual(obs['telemetry'][-1, -2:, 1].tolist(), [0, 1])
        self.assertEqual(obs['telemetry'][-1, -1, 0], .5)

    def test_overcapacity_and_unknown_telemetry(self):
        with self.assertRaisesRegex(ValueError, 'capacity'):
            self.observe([OnlineJob('a', 'demo', 'synthetic', 3, 0, True), OnlineJob('b', 'demo', 'synthetic', 2, 0, True)])
        with self.assertRaisesRegex(ValueError, 'telemetry'):
            self.observe([OnlineJob('a', 'demo', 'synthetic', 1, 0, False, 0, (100.,))])

    def test_policy_action_mapping_and_wait_cadence(self):
        now = 1700000000.
        date = datetime.fromtimestamp(now, timezone.utc).isoformat()
        jobs = [make_job(Workload('a', 1, 1), 0, 'demo-test', 'demo'), make_job(Workload('b', 1, 1), 1, 'demo-test', 'demo')]
        for job in jobs:
            job['metadata']['creationTimestamp'] = date
        class Model:
            bank = self.bank
            logits = torch.tensor([0., 1., 2.])
            def __call__(self, obs, mode):
                return {'logits': self.logits}
        model = Model()
        loaded = SimpleNamespace(args=self.args, metadata=self.metadata, select=lambda _: model)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'snapshot.json'
            path.write_text(json.dumps(dict(observed_at=date, jobs={j['metadata']['name']: dict(family='demo', model='synthetic') for j in jobs}, pv_history_watts=[180.]*8, daily_prices_usd_kwh=[.1]*48, day_minutes=0, pv_scale_watts=400, price_scale_usd_kwh=.1)))
            policy = TigerPolicy(loaded, 'joint', path)
            with patch('tiger_ppo.tiger_policy.time.time', return_value=now):
                self.assertEqual(policy(jobs, 4), (None, 4))
                model.logits = torch.tensor([0., 2., 1.])
                self.assertEqual(policy(jobs, 4), (None, 4))
                with self.assertRaisesRegex(ValueError, 'capacity'):
                    policy(jobs, 3)
            policy.wait_until = 0
            with patch('tiger_ppo.tiger_policy.time.time', return_value=now):
                self.assertEqual(policy(jobs, 4), ('demo-test-b', 4))
            with patch('tiger_ppo.tiger_policy.time.time', return_value=now+61):
                with self.assertRaisesRegex(ValueError, 'stale'):
                    policy(jobs, 4)


if __name__ == '__main__':
    unittest.main()
