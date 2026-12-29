import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from tiger_ppo.replay_runner import run, read_completed
from tiger_ppo.history_cache import exact_history_cache
from tiger_ppo.cpu_interpolation import numpy_interpolate
from scheduler_modules.joint_model import interpolate


class ReplayRecoveryTests(unittest.TestCase):
    def test_shared_arrivals_field_and_resume(self):
        fake_env = SimpleNamespace(execute=lambda action: None)
        fake_loader = SimpleNamespace(select=lambda mode: object(), replay=lambda *args: (fake_env, {'arrivals': 1, 'workload_sha256': 'test'}))
        metrics = {'arrivals': 1, 'completed': 1, 'all_completed': True, 'electricity_cost_usd': 0.1}
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/'run'
            with patch('tiger_ppo.replay_runner.LoadedPolicy', return_value=fake_loader), patch('tiger_ppo.replay_runner.rollout', return_value=(metrics, [])) as replay:
                run(['fixture']*4,target,('fifo',),('spring',),(.7,),(102,),24)
                run(['fixture']*4,target,('fifo',),('spring',),(.7,),(102,),24,resume=True)
                self.assertEqual(replay.call_count,1)
            rows=read_completed(target)
            self.assertEqual(len(rows),1)
            self.assertEqual(next(iter(rows.values()))['arrivals'],1)
            self.assertTrue((target/'results.csv').exists())

    def test_independent_interpolation_matches_original(self):
        generator = torch.Generator().manual_seed(448)
        curves = torch.rand(5, 8, 64, generator=generator)
        progress = torch.rand(5, 8, 288, generator=generator) * 3 - 1
        with torch.inference_mode():
            self.assertTrue(torch.equal(interpolate(curves, progress), numpy_interpolate(curves, progress)))

    def test_exact_cache_respects_ordered_batch(self):
        class Encoder(torch.nn.Module):
            def forward(self, bank, indices):
                return indices.float().reshape(-1,1),torch.tensor(2.)
        model=torch.nn.Module();model.history_encoder=Encoder();model.eval()
        restore,entries=exact_history_cache(model,audit_every=1)
        bank=object()
        with torch.inference_mode():
            first=model.history_encoder(bank,torch.tensor([1,2]))
            cached=model.history_encoder(bank,torch.tensor([1,2]))
            reversed_ids=model.history_encoder(bank,torch.tensor([2,1]))
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(first,cached)))
        self.assertEqual(len(entries),2)
        self.assertFalse(torch.equal(first[0],reversed_ids[0]))
        restore()

if __name__ == '__main__':unittest.main()
