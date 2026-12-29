"""Construct policy observations from submitted metadata and causal measurements."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class OnlineJob:
    template_id: str  # unique Kubernetes Job name
    family: str
    model: str
    gpus: int
    wait_minutes: float
    admitted: bool = False
    elapsed_minutes: float = 0.
    power_watts: tuple = ()  # aggregate completed one-minute samples; None means missing


def observation(jobs, metadata, bank, args, pv_history, daily_prices, day_minutes,
                pv_scale, price_scale, time_slot):
    if not jobs or len({j.template_id for j in jobs}) != len(jobs):
        raise ValueError('Expected nonempty unique jobs')
    if any(not 0 < j.gpus <= args.capacity_gpus or j.wait_minutes < 0 or j.elapsed_minutes < 0 for j in jobs):
        raise ValueError('Invalid job capacity or age')
    waiting = [j for j in jobs if not j.admitted]
    admitted = [j for j in jobs if j.admitted]
    jobs = waiting + admitted
    free = args.capacity_gpus - sum(j.gpus for j in admitted)
    if free < 0:
        raise ValueError('Reserved capacity exceeds model capacity')
    feasible = [j for j in waiting if j.gpus <= free]
    urgent = [j for j in feasible if j.wait_minutes >= args.max_wait_minutes - args.sla_guard_minutes]
    candidates = urgent[:1] if urgent else feasible[:args.max_candidates]
    action_ids = [j.template_id for j in candidates] + [None]
    mask = np.ones(len(action_ids), bool)
    if urgent:
        mask[-1] = False
    pv = np.asarray(pv_history, np.float32)
    prices = np.asarray(daily_prices, np.float64)
    if pv.shape != (args.energy_lookback,) or not np.isfinite(pv).all() or (pv < 0).any() or prices.shape != (48,) or not np.isfinite(prices).all() or not np.isfinite([day_minutes, pv_scale, price_scale]).all() or pv_scale <= 0 or price_scale <= 0:
        raise ValueError('Invalid causal energy history or known daily tariff')
    telemetry = np.zeros((len(jobs), args.telemetry_steps, 2), np.float32)
    for i, job in enumerate(jobs):
        samples = job.power_watts[-args.telemetry_steps:]
        if samples and not job.admitted:
            raise ValueError('Queued job cannot have running telemetry')
        for k, watts in enumerate(samples, args.telemetry_steps - len(samples)):
            if watts is not None:
                if not np.isfinite(watts) or watts < 0:
                    raise ValueError('Invalid measured power')
                telemetry[i, k] = [watts / job.gpus / 350, 1]
    peers, peer_masks, levels = zip(*(bank.retrieve(j, metadata) for j in jobs))
    offsets = np.arange(1, args.forecast_steps + 1) * args.forecast_step_minutes
    phase = day_minutes / 1440 * 2 * np.pi
    future = (day_minutes + offsets) / 1440 * 2 * np.pi
    plan = np.arange(args.cost_step_minutes / 2, args.planning_hours * 60, args.cost_step_minutes)
    def tariff(minutes):
        return prices[((day_minutes + minutes) % 1440 // 30).astype(int)]
    ids = [j.template_id for j in jobs]
    return dict(ids=ids, meta=np.stack([metadata.encode(j) for j in jobs]), peers=np.asarray(peers),
                peer_mask=np.asarray(peer_masks), peer_levels=np.asarray(levels, np.float32),
                telemetry=telemetry, elapsed_minutes=np.asarray([j.elapsed_minutes if j.admitted else 0 for j in jobs], np.float32),
                active=np.asarray([j.admitted for j in jobs], np.float32), gpus=np.asarray([j.gpus for j in jobs], np.float32),
                wait_minutes=np.asarray([0 if j.admitted else j.wait_minutes for j in jobs], np.float32),
                candidate_rows=[ids.index(n) for n in action_ids[:-1]], action_ids=action_ids, action_mask=mask,
                context=np.asarray([free / args.capacity_gpus, len(waiting) / max(1, args.max_candidates), pv[-1] / pv_scale, tariff(np.asarray(0)) / price_scale], np.float32),
                pv_history=pv / pv_scale, calendar=np.asarray([np.sin(phase), np.cos(phase)], np.float32),
                future_calendar=np.stack([np.sin(future), np.cos(future)], -1).astype(np.float32), prices=tariff(offsets).astype(np.float32),
                pv_scale=pv_scale, price_scale=price_scale, forecast_minutes=offsets.astype(np.float32),
                planning_prices=tariff(plan), tail_price=float(prices.mean()), energy_day_minutes=day_minutes, time_slot=time_slot)
