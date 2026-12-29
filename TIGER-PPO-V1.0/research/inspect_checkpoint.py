"""Read-only, restricted inspection of a trusted research checkpoint."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    args = p.parse_args()
    import torch

    try:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    except Exception as exc:
        p.exit(1, f"Restricted checkpoint load failed; no unsafe fallback attempted: {exc}\n")
    if not isinstance(saved, dict):
        p.exit(1, "Expected a checkpoint dictionary.\n")
    states = saved.get("policies", saved.get("states", {}))
    config = saved.get("config", saved.get("signature", {}))
    if not isinstance(states, dict) or not isinstance(config, dict):
        p.exit(1, "Unexpected checkpoint structure.\n")
    fields = ("code_sha256", "capacity_gpus", "profile_bins", "hidden",
              "history_neighbors", "peers", "telemetry_steps", "metadata_mode",
              "split_mode", "split_seed", "seasons", "train_episodes",
              "forecast_minutes", "planning_hours", "residual_bound")
    summary = {
        "top_level_keys": sorted(saved),
        "policies": sorted(states),
        "config": {k: config.get(k) for k in fields},
        "split_counts": {k: len(v) for k, v in saved.get("job_ids", {}).items()},
        "state_dicts": {},
    }
    for name, state in states.items():
        if isinstance(state, dict):
            summary["state_dicts"][name] = {
                "tensor_count": sum(isinstance(v, torch.Tensor) for v in state.values()),
                "bank_keys": {k: list(v.shape) for k, v in state.items()
                              if k.startswith("bank.") and isinstance(v, torch.Tensor)}
            }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
