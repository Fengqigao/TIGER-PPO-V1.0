"""Restricted checkpoint compatibility and deterministic held-out action check."""
import argparse
import json
import torch
from tiger_ppo.policy_loader import LoadedPolicy
from scheduler_modules.joint_train import rollout
from tiger_ppo.online_observation import OnlineJob, observation
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'dataset', 'pv_csv', 'price_csv'):
        p.add_argument(name)
    p.add_argument('--hours', type=float, default=.25)
    args = p.parse_args()
    loaded = LoadedPolicy(args.checkpoint, args.dataset, args.pv_csv, args.price_csv)
    for mode in ('cost_only', 'frozen', 'joint'):
        model = loaded.select(mode)
        env, audit = loaded.replay('spring', args.hours, .7, 101)
        while not env.wait:
            env.execute(None)
        obs = env.observe()
        energy = env.energy
        coordinate = env.start + env.t * loaded.args.slot_seconds / energy.interval
        ix = int(coordinate)
        day = ix // 48 * 48
        live = [OnlineJob(i, env.instances[i][1].family, env.instances[i][1].model,
                          env.instances[i][1].gpus, float(obs["wait_minutes"][row])) for row, i in enumerate(obs["ids"])]
        online = observation(live, loaded.metadata, model.bank, loaded.args,
                             energy.pv[ix-loaded.args.energy_lookback+1:ix+1], energy.price[day:day+48],
                             coordinate*energy.interval/60, energy.scale, energy.price_scale, env.t)
        for key in ("meta", "peers", "peer_mask", "telemetry", "context", "pv_history", "planning_prices", "action_mask"):
            np.testing.assert_allclose(online[key], obs[key], rtol=1e-5, atol=1e-6)
        with torch.inference_mode():
            out = model(obs, mode)
            repeat = model(obs, mode)
            adapted = model(online, mode)
            torch.testing.assert_close(adapted["logits"], out["logits"])
            assert torch.isfinite(out['logits']).all() and torch.equal(out['logits'], repeat['logits'])
            index = int(out['logits'].argmax())
            assert obs['action_mask'][index]
            print(json.dumps({'mode': mode, 'action': obs['action_ids'][index], 'logits': out['logits'].tolist(), 'costs': out['costs'].tolist(), **audit}), flush=True)
            metrics, _ = rollout(model, env, mode)
            assert metrics['all_completed']
            print(json.dumps({'mode': mode, 'metrics': metrics}), flush=True)


if __name__ == '__main__':
    main()
