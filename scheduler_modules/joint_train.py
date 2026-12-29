"""PPO updates recompute raw observations, preserving encoder gradients."""
from __future__ import annotations

import copy
import numpy as np
import torch
from torch.nn import functional as F

from .joint_env import JointEnv


def rollout(model, env, mode, training=False, decision_log=None):
    trajectory=[]; reward=0.; cost=0.; elapsed=0
    while not env.done:
        candidates,mask=env.candidates()
        if not candidates:
            action=None
        elif mode=='fifo':
            action=candidates[0]
        elif int(mask.sum())==1:
            action=candidates[0]
        else:
            obs=env.observe()
            with torch.no_grad():
                out=model(obs,mode)
                dist=torch.distributions.Categorical(logits=out['logits'])
                a=dist.sample() if training else out['logits'].argmax()
            ai=int(a); action=obs['action_ids'][ai]
            if training:
                if trajectory:
                    trajectory[-1].update(reward=reward,cost=cost,elapsed=elapsed)
                trajectory.append({'obs':obs,'labels':env.labels(obs),'action':ai,
                    'logp':float(dist.log_prob(a)),'value':float(out['value']),
                    'cost_value':float(out['cost_value'])})
                reward=cost=0.; elapsed=0
            env.policy_choices+=1
            if action is None:
                env.voluntary_waits+=1
            if decision_log is not None:
                decision_log.append({'time_slot':env.t,'action':'wait' if action is None else 'start',
                    'instance_id':action,'queue':len(env.wait),'active':len(env.active),
                    'free_gpus':env.free,'action_costs':out['costs'].cpu().tolist()})
        r,c,dt=env.execute(action)
        reward+=r; cost+=c; elapsed+=dt
    if trajectory:
        trajectory[-1].update(reward=reward,cost=cost,elapsed=elapsed)
    return env.metrics(),trajectory


def gae(trajectory, key, value_key, lam):
    advantages=np.zeros(len(trajectory),np.float32); last=0.
    for i in range(len(trajectory)-1,-1,-1):
        vnext=trajectory[i+1][value_key] if i+1<len(trajectory) else 0.
        delta=trajectory[i][key]+vnext-trajectory[i][value_key]
        # Instantaneous dispatches have elapsed=0; do not decay credit between
        # multiple starts at the same simulation timestamp.
        last=delta+(lam**trajectory[i]['elapsed'])*last
        advantages[i]=last
    return advantages,advantages+np.asarray([t[value_key] for t in trajectory],np.float32)


def learn(model, optimizer, trajectory, mode, args, rng, observed_sla_rate=None):
    if not trajectory:
        return {'loss':0.,'updated_decisions':0}
    ra,rt=gae(trajectory,'reward','value',args.gae_lambda)
    ca,ct=gae(trajectory,'cost','cost_value',args.gae_lambda)
    advantages=ra-float(model.sla_lambda)*ca
    advantages=(advantages-advantages.mean())/(advantages.std()+1e-8)
    losses=[]; auxes=[]; clips=[]
    for _ in range(args.ppo_epochs):
        order=rng.permutation(len(trajectory))
        for first in range(0,len(order),args.minibatch_size):
            group=order[first:first+args.minibatch_size]
            optimizer.zero_grad(); batch_loss=0.
            # Different queue lengths preclude simple stacking; accumulate a
            # small minibatch while recomputing all trainable modules.
            for ix in group:
                t=trajectory[ix]; out=model(t['obs'],mode)
                dist=torch.distributions.Categorical(logits=out['logits'])
                action=torch.tensor(t['action'],device=model.device)
                ratio=(dist.log_prob(action)-t['logp']).exp()
                advantage=torch.tensor(advantages[ix],device=model.device)
                actor=-torch.minimum(ratio*advantage,ratio.clamp(1-args.ppo_clip,1+args.ppo_clip)*advantage)
                value=F.smooth_l1_loss(out['value'],torch.tensor(rt[ix],device=model.device))
                cv=F.smooth_l1_loss(out['cost_value'],torch.tensor(ct[ix],device=model.device))
                if mode=='joint':
                    auxiliary,_=model.auxiliary(t['obs'],t['labels'],out)
                else:
                    auxiliary=out['value']*0
                loss=actor+.5*value+.5*cv-args.entropy_weight*dist.entropy()+args.aux_weight*auxiliary
                (loss/len(group)).backward()
                batch_loss+=float(loss.detach())/len(group)
                auxes.append(float(auxiliary.detach())); clips.append(float(abs(float(ratio.detach())-1)>args.ppo_clip))
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step(); losses.append(batch_loss)
    episode_cost=float(observed_sla_rate) if observed_sla_rate is not None else sum(t['cost'] for t in trajectory)
    with torch.no_grad():
        model.sla_lambda.add_(args.sla_dual_lr*(episode_cost-args.sla_target_rate)).clamp_(0,args.sla_lambda_max)
    return {'loss':float(np.mean(losses)),'aux_loss':float(np.mean(auxes)),
            'clip_fraction':float(np.mean(clips)),'updated_decisions':len(trajectory),
            'sla_lambda':float(model.sla_lambda)}


def pretrain(model, splits, metadata, energies, args, rng):
    optimizer=torch.optim.Adam(model.parameters(),lr=args.pretrain_lr)
    logs=[]; pool=splits['train']; seasons=list(energies)
    for step in range(args.pretrain_steps):
        job=pool[int(rng.integers(len(pool)))]; energy=energies[seasons[step%len(seasons)]]
        start=energy.choose_start('train',job.duration/3600+1,args.forecast_minutes/60+1,args.energy_lookback,rng)
        local=copy.copy(args); local.episode_hours=job.duration/3600+1
        env=JointEnv([(0,job)],metadata,model.bank,energy,start,local,step)
        if rng.random()<.75:
            age=int(rng.integers(0,max(1,int(np.ceil(job.duration/args.slot_seconds)))))
            env.execute(0); env.t=age
            first=max(0,age-args.telemetry_steps)
            env.observed[0]=[job.energy_joules(t*args.slot_seconds,(t+1)*args.slot_seconds)/args.slot_seconds
                             for t in range(first,age)]
        obs=env.observe(); d=model.demand(obs); pv=model.pv(obs)
        loss,parts=model.auxiliary(obs,env.labels(obs),{'demand':d,'pv':pv})
        optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step()
        logs.append({'step':step,'loss':float(loss.detach()),**parts})
        if (step+1)%max(1,min(20,args.pretrain_steps))==0:
            print(f'pretrain {step+1}/{args.pretrain_steps}: loss={float(loss.detach()):.5f}',flush=True)
    return logs


def freeze_predictors(model):
    for name, parameter in model.named_parameters():
        if name.startswith(('history_encoder.','query.','telemetry.','update.',
                            'duration_shift.','power_shift.','pv_gru.','pv_head.')):
            parameter.requires_grad_(False)
