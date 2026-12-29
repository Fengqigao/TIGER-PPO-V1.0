"""Trainable historical retrieval, causal demand updates, PV head and PPO policy.

The cost layer differentiates continuous power/mixture predictions. FIFO rollout
start times, feasibility masks and categorical scenario choices are discrete and
are deliberately treated as fixed inside each forward pass. No simulator gradient
or calibrated joint-risk guarantee is claimed.
"""
from __future__ import annotations

import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def tensor(x, device, dtype=torch.float32):
    return torch.as_tensor(x, dtype=dtype, device=device)


def save_gather_failure(curves, progress, position, indices, stage):
    folder = Path(os.environ.get('JOINT_GATHER_DEBUG_DIR', 'gather_debug'))
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, prefix='gather_', suffix='.pt', delete=False) as handle:
        torch.save({
            'curves': curves.detach().cpu(), 'progress': progress.detach().cpu(),
            'position': position.detach().cpu(), 'indices': indices.detach().cpu(),
            'stage': stage, 'torch_version': str(torch.__version__),
            'cpu_capability': torch.backends.cpu.get_cpu_capability(),
            'threads': torch.get_num_threads(),
        }, handle)
    return handle.name


def interpolate(curves, progress):
    """Linear lookup: curves [N,K,B], progress [N,K,H]."""
    position = progress.clamp(0, 1) * (curves.shape[-1]-1)
    if not torch.isfinite(position).all():
        raise FloatingPointError('Non-finite position in job power curve interpolation.')
    lower = position.floor().long()
    upper = (lower+1).clamp_max(curves.shape[-1]-1)
    indices = torch.stack((lower, upper), dim=-1).flatten(-2)
    if indices.numel() and os.environ.get('JOINT_GATHER_DEBUG_DIR'):
        minimum, maximum = torch.aminmax(indices)
        if int(minimum) < 0 or int(maximum) >= curves.shape[-1]:
            snapshot = save_gather_failure(curves, progress, position, indices, 'before_gather')
            raise RuntimeError(f'Invalid curve indices before gather: [{minimum}, {maximum}]; snapshot: {snapshot}')
    try:
        endpoints = curves.gather(-1, indices).unflatten(-1, (-1, 2))
    except RuntimeError as exc:
        snapshot = save_gather_failure(curves, progress, position, indices, 'gather_failed')
        raise RuntimeError(f'Curve lookup failed; snapshot: {snapshot}; original error: {exc}') from exc
    fraction = position-lower
    return endpoints[...,0]*(1-fraction) + endpoints[...,1]*fraction


class HistoryBank(nn.Module):
    def __init__(self, jobs, metadata, bins, peers):
        super().__init__()
        self.ids = [j.template_id for j in jobs]
        self.labels = [metadata.label(j) for j in jobs]
        self.gpus = np.asarray([j.gpus for j in jobs])
        self.peers = peers
        self.register_buffer('meta', tensor(np.stack([metadata.encode(j) for j in jobs]), 'cpu'))
        self.register_buffer('curves', tensor(np.stack([j.profile(bins) for j in jobs])/350., 'cpu'))
        self.register_buffer('durations', tensor([j.duration/60 for j in jobs], 'cpu'))
        self.node_offsets=[0]
        nodes=[]; neighbors=[]; neighbor_masks=[]
        for job in jobs:
            if job.gpu_history is None:
                raise ValueError('Historical GNN-GRU requires per-GPU telemetry. Rebuild the raw-job dataset.')
            history=np.asarray(job.gpu_history,np.float32)
            if history.shape!=(bins,job.gpus,9) or not np.isfinite(history).all():
                raise ValueError(f'Invalid per-GPU history for {job.template_id}.')
            nodes.append(history.transpose(1,0,2))
            # Similarity graph is computed ONLY for completed history jobs.
            signal=history[:,:,[0,1,5]].transpose(1,2,0)
            signal=signal-signal.mean(-1,keepdims=True)
            norm=np.sqrt((signal**2).sum(-1,keepdims=True)).clip(1e-8)
            signal=signal/norm
            similarity=np.einsum('gft,hft->gh',signal,signal)/3
            np.fill_diagonal(similarity,-np.inf)
            local=np.zeros((job.gpus,8),np.int64); valid_neighbors=np.zeros((job.gpus,8),np.float32)
            for g in range(job.gpus):
                selected=np.argsort(-similarity[g],kind='stable')
                selected=selected[similarity[g,selected]>0][:8]
                if not len(selected): selected=np.asarray([g])
                local[g]=g; local[g,:len(selected)]=selected
                valid_neighbors[g,:len(selected)]=1
            neighbors.append(local+self.node_offsets[-1])
            neighbor_masks.append(valid_neighbors)
            self.node_offsets.append(self.node_offsets[-1]+job.gpus)
        self.register_buffer('node_history',tensor(np.concatenate(nodes),'cpu'))
        self.register_buffer('neighbors',tensor(np.concatenate(neighbors),'cpu',torch.long))
        self.register_buffer('neighbor_mask',tensor(np.concatenate(neighbor_masks),'cpu'))
        self.log_duration_scale = float(np.median([j.duration/60 for j in jobs]))

    def retrieve(self, job, metadata):
        family, model = metadata.label(job)
        allowed = np.asarray([i != job.template_id for i in self.ids])
        levels = [np.asarray([m == model and f == family for f,m in self.labels]) & (self.gpus == job.gpus),
                  np.asarray([f == family for f,m in self.labels]) & (self.gpus == job.gpus),
                  self.gpus == job.gpus, allowed]
        chosen = []; level = 0
        for level, matches in enumerate(levels):
            found = np.flatnonzero(matches & allowed)
            if len(found) >= min(2, self.peers) or level == len(levels)-1:
                chosen = found; break
        if len(chosen) == 0:
            raise ValueError('No historical peer remains after self exclusion.')
        # A deterministic spread avoids selecting only adjacent duplicate experiments.
        if len(chosen) > self.peers:
            chosen = chosen[np.linspace(0, len(chosen)-1, self.peers).astype(int)]
        indices = np.resize(chosen, self.peers)
        mask = np.arange(self.peers) < len(chosen)
        return indices.astype(np.int64), mask, level


class HistoricalGNNGRU(nn.Module):
    """Sparse per-progress GPU message passing, per-device GRU, job pooling."""
    def __init__(self,metadata_dim,hidden,bins,neighbors=8):
        super().__init__()
        if not 1<=neighbors<=8: raise ValueError('History neighbors must be between 1 and 8.')
        self.k=neighbors; self.bins=bins
        self.input=nn.Linear(9,hidden)
        self.message=nn.Sequential(nn.Linear(2*hidden,hidden),nn.ReLU(),nn.Linear(hidden,hidden))
        self.gru=nn.GRU(hidden,hidden,batch_first=True)
        self.pool=nn.Sequential(nn.Linear(3*hidden+metadata_dim+1,hidden),nn.Tanh(),nn.Linear(hidden,hidden))
        self.decoder=nn.Linear(hidden,bins*8)

    def forward(self,bank,job_indices):
        indices=job_indices.detach().cpu().tolist()
        ranges=[(bank.node_offsets[i],bank.node_offsets[i+1]) for i in indices]
        nodes=torch.cat([torch.arange(a,b,device=job_indices.device) for a,b in ranges])
        remap=torch.full((len(bank.node_history),),-1,dtype=torch.long,device=nodes.device)
        remap[nodes]=torch.arange(len(nodes),device=nodes.device)
        nei=remap[bank.neighbors[nodes,:self.k]]
        if bool((nei<0).any()): raise ValueError('Historical graph crossed a job boundary.')
        raw=bank.node_history[nodes]
        q=F.relu(self.input(raw)); neighbor_mask=bank.neighbor_mask[nodes,:self.k]
        message=(q[nei]*neighbor_mask[:,:,None,None]).sum(1)/neighbor_mask.sum(1)[:,None,None].clamp_min(1)
        mixed=F.relu(q+self.message(torch.cat([q,message],-1)))
        _,hidden=self.gru(mixed); device_states=hidden[-1]
        pooled=[]; targets=[]; offset=0
        for i,(a,b) in zip(indices,ranges):
            n=b-a; z=device_states[offset:offset+n]; x=raw[offset:offset+n]; offset+=n
            mean=z.mean(0); spread=((z-mean).square().mean(0)+1e-6).sqrt()
            pooled.append(torch.cat([mean,spread,z.max(0).values,bank.meta[i],torch.log1p(bank.durations[i]).reshape(1)/8]))
            primary=x[:,:,:3]
            targets.append(torch.cat([primary.mean(0),primary.std(0,unbiased=False),
                                      x[:,:,5].mean(0)[:,None],x[:,:,3].mean(0)[:,None]],-1))
        embedding=self.pool(torch.stack(pooled))
        prediction=self.decoder(embedding).reshape(-1,self.bins,8)
        reconstruction=F.smooth_l1_loss(prediction,torch.stack(targets))
        return embedding,reconstruction


class JointScheduler(nn.Module):
    def __init__(self, bank, metadata_dim, args, pv_baseline):
        super().__init__()
        self.bank = bank; self.args = args
        h = args.hidden
        self.history_encoder = HistoricalGNNGRU(metadata_dim,h,args.profile_bins,getattr(args,'history_neighbors',8))
        self.query = nn.Sequential(nn.Linear(metadata_dim, h), nn.Tanh(), nn.Linear(h,h))
        self.telemetry = nn.GRU(2, h, batch_first=True)
        self.update = nn.Sequential(nn.Linear(2*h+3, h), nn.Tanh(), nn.Linear(h,h))
        self.duration_shift = nn.Linear(h,1); self.power_shift = nn.Linear(h,1)
        nn.init.zeros_(self.duration_shift.weight); nn.init.zeros_(self.duration_shift.bias)
        nn.init.zeros_(self.power_shift.weight); nn.init.zeros_(self.power_shift.bias)
        self.pv_gru = nn.GRU(1,h,batch_first=True)
        self.pv_head = nn.Sequential(nn.Linear(h+4,h),nn.Tanh(),nn.Linear(h,3))
        self.job_state = nn.Sequential(nn.Linear(h+7,h),nn.Tanh())
        self.attention = nn.MultiheadAttention(h, 4, batch_first=True)
        self.actor = nn.Sequential(nn.Linear(2*h+4,h),nn.Tanh(),nn.Linear(h,1))
        self.wait_actor = nn.Sequential(nn.Linear(h+4,h),nn.Tanh(),nn.Linear(h,1))
        self.critic = nn.Sequential(nn.Linear(h+4,h),nn.Tanh(),nn.Linear(h,1))
        self.cost_critic = nn.Sequential(nn.Linear(h+4,h),nn.Tanh(),nn.Linear(h,1))
        self.register_buffer('pv_baseline', tensor(pv_baseline, 'cpu'))
        self.register_buffer('sla_lambda', torch.tensor(args.sla_lambda_init))

    @property
    def device(self):
        return next(self.parameters()).device

    def demand(self, obs):
        dev = self.device
        meta = tensor(obs['meta'],dev); peers = tensor(obs['peers'],dev,torch.long)
        pmask = tensor(obs['peer_mask'],dev,torch.bool)
        curves = self.bank.curves[peers]; base_d = self.bank.durations[peers]
        unique,inverse=torch.unique(peers,sorted=True,return_inverse=True)
        encoded,reconstruction=self.history_encoder(self.bank,unique)
        keys=encoded[inverse]
        q = self.query(meta)
        telemetry = tensor(obs['telemetry'],dev)
        _, hidden = self.telemetry(telemetry)
        ages = tensor(obs['elapsed_minutes'],dev)
        extra = torch.stack([torch.log1p(ages)/8,tensor(obs['active'],dev),telemetry[:,-1,1]],-1)
        belief = self.update(torch.cat([q,hidden[-1],extra],-1))
        logits = ((q+belief)[:,None,:]*keys).sum(-1)/np.sqrt(keys.shape[-1])
        # Known survival is evidence. Soft survival avoids an all-zero posterior.
        logits = logits + torch.where(tensor(obs['active'],dev)[:,None]>0,
                                       F.logsigmoid((base_d-ages[:,None])/10),torch.zeros_like(base_d))
        weights = logits.masked_fill(~pmask,-1e9).softmax(-1)
        durations = base_d*torch.exp(.7*torch.tanh(self.duration_shift(belief)))
        # If every supported historical duration is exhausted, activate a documented
        # broad tail extension rather than predicting immediate certain completion.
        exhausted = ((base_d <= ages[:,None]) | ~pmask).all(-1,keepdim=True)
        durations = torch.where(exhausted, ages[:,None]+durations*.5, durations)
        gain = torch.exp(.3*torch.tanh(self.power_shift(belief)))
        return {'weights':weights,'curves':curves*gain[...,None],
                'durations':durations,'belief':belief,'ages':ages,
                'history_reconstruction':reconstruction}

    def power(self, d, relative_minutes):
        """Expected aggregate watts, preserving each peer's own duration/curve."""
        progress = relative_minutes[:,None,:]/d['durations'][...,None].clamp_min(.01)
        p = interpolate(d['curves'],progress)*350
        alive = (relative_minutes[:,None,:] < d['durations'][...,None]) & (relative_minutes[:,None,:]>=0)
        return (p*alive*d['weights'][...,None]).sum(1)

    def pv(self, obs):
        dev=self.device; history=tensor(obs['pv_history'],dev)[None,:,None]
        _,h=self.pv_gru(history)
        calendar=tensor(obs['future_calendar'],dev)
        context=torch.cat([h[-1].expand(len(calendar),-1),tensor(obs['calendar'],dev).expand(len(calendar),-1),calendar],-1)
        raw=self.pv_head(context)
        median=torch.sigmoid(raw[:,0]); low=median*torch.sigmoid(raw[:,1])
        high=median+(1-median)*torch.sigmoid(raw[:,2])
        return torch.stack([low,median,high],-1)*float(obs['pv_scale'])

    def plan(self, obs, durations, action):
        """Common FIFO continuation, no future arrivals or true end times.

        Returns projected start times in minutes relative to now. Every action
        accounts for all released waiting jobs, including masked candidates.
        """
        g=obs['gpus']; active=np.asarray(obs['active'],bool)
        elapsed=obs['elapsed_minutes']; starts=np.full(len(g),np.nan)
        running=[]; free=self.args.capacity_gpus
        for i in np.flatnonzero(active):
            starts[i]=-elapsed[i]; running.append((max(.01,durations[i]-elapsed[i]),int(g[i])))
            free-=int(g[i])
        queue=list(np.flatnonzero(~active)); time=0.
        if action is not None:
            starts[action]=0.; free-=int(g[action]); running.append((max(.01,durations[action]),int(g[action])))
            queue.remove(action)
        else:
            time=self.args.slot_seconds/60
        while queue:
            released=[x for x in running if x[0]<=time+1e-8]
            free+=sum(x[1] for x in released); running=[x for x in running if x[0]>time+1e-8]
            feasible=[i for i in queue if g[i]<=free]
            if feasible:
                i=feasible[0]; queue.remove(i); starts[i]=time
                free-=int(g[i]); running.append((time+max(.01,durations[i]),int(g[i])))
            elif running:
                time=min(x[0] for x in running)
            else:
                raise ValueError('Planning encountered a job larger than cluster capacity.')
        return starts

    def action_costs(self, obs, d, pv):
        dev=self.device; args=self.args
        mean_d=(d['weights']*d['durations']).sum(-1)
        costs=[]
        # Same grid and tail coefficients for every alternative.
        minutes=np.arange(args.cost_step_minutes/2,args.planning_hours*60,args.cost_step_minutes)
        grid=tensor(minutes,dev)
        native=tensor(obs['forecast_minutes'],dev)
        idx=np.searchsorted(obs['forecast_minutes'],minutes,side='left').clip(0,len(obs['forecast_minutes'])-1)
        idx=tensor(idx,dev,torch.long)
        within=grid<=native[-1]
        phase=((float(obs['energy_day_minutes'])+minutes)%1440/30).astype(int)
        tail_pv=self.pv_baseline[tensor(phase,dev,torch.long)]*float(obs['pv_scale'])
        # Future typical prices are explicitly known to every policy.
        price=tensor(obs['planning_prices'],dev)
        pv_grid=torch.where(within,pv[idx,1],tail_pv)
        g=tensor(obs['gpus'],dev)
        labels=list(obs['candidate_rows'])+[None]
        fixed_d=mean_d.detach().cpu().numpy()
        stress_pv=torch.where(within,pv[idx,0],tail_pv) if args.risk_weight else None
        for action in labels:
            st=self.plan(obs,fixed_d,action)
            stt=tensor(st,dev)
            rel=grid[None,:]-stt[:,None]
            watts=(self.power(d,rel)*g[:,None]).sum(0)
            energy=(F.relu(watts-pv_grid)*price).sum()*args.cost_step_minutes/60000
            # Queue hours are used consistently in actual reward and prior.
            waits=stt.clamp_min(0).sum()/60
            # Explicit approximation for energy extending past the planning grid.
            edge=args.planning_hours*60
            residual=(mean_d+stt-edge).clamp_min(0)
            avg_w=(d['curves'].mean(-1)*d['weights']).sum(-1)*350*g
            tail=(residual*avg_w).sum()/60000*float(obs['tail_price'])
            score=energy+args.delay_weight*waits+tail
            if stress_pv is not None:
                stress=(F.relu(watts-stress_pv)*price).sum()*args.cost_step_minutes/60000
                score=score+args.risk_weight*(stress-energy).clamp_min(0)
            costs.append(score)
        return torch.stack(costs)

    def forward(self, obs, mode='joint'):
        d=self.demand(obs); pv=self.pv(obs)
        # Frozen models are still recomputed, enabling a matched joint-vs-frozen ablation.
        if mode=='frozen':
            d={k:v.detach() for k,v in d.items()}; pv=pv.detach()
        costs=self.action_costs(obs,d,pv)
        dev=self.device
        remaining=(d['durations']-d['ages'][:,None]).clamp_min(0)
        rem=(remaining*d['weights']).sum(-1)
        sd=(((remaining-rem[:,None])**2*d['weights']).sum(-1)+1e-6).sqrt()
        features=torch.stack([tensor(obs['gpus'],dev)/self.args.capacity_gpus,
                              tensor(obs['active'],dev),tensor(obs['wait_minutes'],dev)/self.args.max_wait_minutes,
                              torch.log1p(rem)/8,torch.log1p(sd)/8,
                              tensor(obs['peer_levels'],dev)/3,
                              -(d['weights']*d['weights'].clamp_min(1e-9).log()).sum(-1)/max(1,np.log(self.args.peers))],-1)
        x=self.job_state(torch.cat([d['belief'],features],-1))
        attn,_=self.attention(x[None],x[None],x[None],need_weights=False)
        x=x+attn[0]; pooled=x.mean(0)
        context=tensor(obs['context'],dev)
        global_state=torch.cat([pooled,context],-1)
        rows=tensor(obs['candidate_rows'],dev,torch.long)
        if len(rows):
            logits=self.actor(torch.cat([x[rows],pooled.expand(len(rows),-1),context.expand(len(rows),-1)],-1)).squeeze(-1)
        else:
            logits=torch.empty(0,device=dev)
        residual=torch.cat([logits,self.wait_actor(global_state).reshape(1)])
        valid=tensor(obs['action_mask'],dev,torch.bool)
        center=costs[valid].mean(); scale=costs[valid].detach().std(unbiased=False).clamp_min(.01)
        normalized=((costs-center)/scale).clamp(-5,5)
        actor=-self.args.prior_strength*normalized
        if mode!='cost_only':
            actor=actor+self.args.residual_bound*torch.tanh(residual)
        actor=actor.masked_fill(~valid,-1e9)
        return {'logits':actor,'value':self.critic(global_state).squeeze(),
                'cost_value':self.cost_critic(global_state).squeeze(),'demand':d,'pv':pv,'costs':costs}

    def auxiliary(self, obs, labels, output=None):
        output=output or self.forward(obs)
        d=output['demand']; dev=self.device
        horizon=tensor(obs['forecast_minutes'],dev)
        rel=d['ages'][:,None]+horizon[None,:]
        pred=self.power(d,rel)/350
        target=tensor(labels['per_gpu_power'],dev)/350
        power=F.smooth_l1_loss(pred,target)
        # Smoothed mixture likelihood of TOTAL duration; conditioning observes age.
        truth=tensor(labels['duration_minutes'],dev).clamp_min(.01).log()
        logd=d['durations'].clamp_min(.01).log()
        logp=-.5*((truth[:,None]-logd)/.5)**2+d['weights'].clamp_min(1e-9).log()
        duration=-torch.logsumexp(logp,-1).mean()
        native=tensor((np.asarray(obs['forecast_minutes'])%30)==0,dev,torch.bool)
        if not bool(native.any()):
            raise ValueError('PV auxiliary loss needs at least one native 30-minute target.')
        target_pv=tensor(labels['pv'],dev)[native,None]
        err=(target_pv-output['pv'][native])/float(obs['pv_scale'])
        q=tensor([.1,.5,.9],dev)
        pv=torch.maximum(q*err,(q-1)*err).mean()
        reconstruction=d.get('history_reconstruction',power*0)
        return power+duration*.1+pv+.1*reconstruction, {'power_loss':float(power.detach()),
                                    'history_reconstruction_loss':float(reconstruction.detach()),
                                    'duration_loss':float(duration.detach()),'pv_loss':float(pv.detach())}
