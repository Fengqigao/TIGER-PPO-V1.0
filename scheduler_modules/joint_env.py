"""Private trace-replay state and causal observations for the joint scheduler."""
from __future__ import annotations

import numpy as np


class JointEnv:
    def __init__(self, instances, metadata, bank, energy, start, args, seed):
        self.instances=instances; self.metadata=metadata; self.bank=bank
        self.energy=energy; self.start=start; self.args=args; self.seed=seed
        self.t=0; self.next=0; self.wait=[]; self.active={}; self.finished={}
        self.started={}; self.breached=set(); self.observed={}
        self.total_cost=0.; self.gpu_kwh=0.; self.pv_kwh=0.; self.grid_kwh=0.
        self.queue_hours=0.; self.voluntary_waits=0; self.policy_choices=0
        self.peer_cache={}; self.max_end=int(np.ceil((args.episode_hours+args.drain_hours)*3600/args.slot_seconds))
        self.offsets=np.arange(1,args.forecast_steps+1)*args.forecast_step_minutes
        self._release()

    def _release(self):
        while self.next<len(self.instances) and self.instances[self.next][0]<=self.t:
            self.wait.append(self.next); self.next+=1

    @property
    def free(self):
        return self.args.capacity_gpus-sum(self.instances[i][1].gpus for i in self.active)

    @property
    def done(self):
        return len(self.finished)==len(self.instances)

    def candidates(self):
        feasible=[i for i in self.wait if self.instances[i][1].gpus<=self.free]
        urgent=[i for i in feasible if (self.t-self.instances[i][0])*self.args.slot_seconds/60
                >=self.args.max_wait_minutes-self.args.sla_guard_minutes]
        if urgent:
            return [urgent[0]], np.asarray([True,False])
        candidates=feasible[:self.args.max_candidates]
        return candidates, np.ones(len(candidates)+1,dtype=bool)

    def observe(self):
        ids=list(self.wait)+sorted(self.active)
        if not ids:
            raise ValueError('Do not request a neural observation of an empty cluster.')
        meta=[]; peers=[]; masks=[]; levels=[]; hist=[]; elapsed=[]; active=[]; waits=[]; gpus=[]
        for i in ids:
            release,job=self.instances[i]
            if job.template_id not in self.peer_cache:
                self.peer_cache[job.template_id]=self.bank.retrieve(job,self.metadata)
            p,m,l=self.peer_cache[job.template_id]
            meta.append(self.metadata.encode(job)); peers.append(p); masks.append(m); levels.append(l)
            h=np.zeros((self.args.telemetry_steps,2),np.float32)
            seen=self.observed.get(i,[])[-self.args.telemetry_steps:]
            if seen:
                h[-len(seen):,0]=np.asarray(seen)/job.gpus/350
                h[-len(seen):,1]=1
            hist.append(h)
            elapsed.append((self.t-self.started[i])*self.args.slot_seconds/60 if i in self.active else 0.)
            active.append(float(i in self.active)); gpus.append(job.gpus)
            waits.append((self.t-release)*self.args.slot_seconds/60 if i in self.wait else 0.)
        candidates,mask=self.candidates()
        seconds=self.t*self.args.slot_seconds
        energy=self.energy.observation(self.start,seconds,self.args.energy_lookback,self.offsets*60)
        plan_minutes=np.arange(self.args.cost_step_minutes/2,self.args.planning_hours*60,self.args.cost_step_minutes)
        # Typical daily tariff is known. Wrap only this explicit 48-step tariff,
        # never the realized PV/weather evaluation source.
        coordinate=self.start+seconds/self.energy.interval
        day_start=int(coordinate)//48*48
        daily=self.energy.price[day_start:day_start+48]
        if len(daily)!=48:
            raise ValueError('Typical tariff source must contain complete 48-step days.')
        phase=(coordinate*self.energy.interval/60+plan_minutes)%1440
        planning_prices=daily[(phase//30).astype(int)]
        current_pv,current_price=self.energy.values(self.start,seconds)
        context=np.asarray([self.free/self.args.capacity_gpus,
                            len(self.wait)/max(1,self.args.max_candidates),
                            float(current_pv)/self.energy.scale,
                            float(current_price)/self.energy.price_scale],np.float32)
        return {**energy,'ids':ids,'meta':np.asarray(meta,np.float32),
                'peers':np.asarray(peers),'peer_mask':np.asarray(masks),
                'peer_levels':np.asarray(levels,np.float32),'telemetry':np.asarray(hist),
                'elapsed_minutes':np.asarray(elapsed,np.float32),'active':np.asarray(active,np.float32),
                'gpus':np.asarray(gpus,np.float32),'wait_minutes':np.asarray(waits,np.float32),
                'candidate_rows':[ids.index(i) for i in candidates],
                'action_ids':candidates+[None],'action_mask':mask,'context':context,
                'forecast_minutes':self.offsets.astype(np.float32),
                'planning_prices':planning_prices,'tail_price':float(np.mean(daily)),
                'energy_day_minutes':coordinate*self.energy.interval/60,
                'time_slot':self.t}

    def labels(self, obs):
        """Training targets only. Never called to construct policy observations."""
        powers=[]; durations=[]
        for row,i in enumerate(obs['ids']):
            job=self.instances[i][1]; age=obs['elapsed_minutes'][row]*60
            powers.append([job.energy_joules(age+h*60,age+h*60+self.args.slot_seconds)
                           /self.args.slot_seconds/job.gpus for h in self.offsets])
            durations.append(job.duration/60)
        pv,_=self.energy.values(self.start,self.t*self.args.slot_seconds+self.offsets*60)
        return {'per_gpu_power':np.asarray(powers,np.float32),
                'duration_minutes':np.asarray(durations,np.float32),'pv':pv.astype(np.float32)}

    def execute(self, action):
        """Return raw dollar reward, normalized new SLA cost and elapsed slots."""
        if action is not None:
            if action not in self.wait or self.instances[action][1].gpus>self.free:
                raise ValueError('Infeasible dispatch.')
            self.wait.remove(action); self.active[action]=True; self.started[action]=self.t
            self.observed[action]=[]
            return 0.,0.,0
        if self.t>=self.max_end:
            raise RuntimeError('Episode exceeded arrival+drain window; refusing incomplete-job cost comparison.')
        seconds=self.t*self.args.slot_seconds
        pv,price=self.energy.values(self.start,seconds)
        joules=0.; completed=[]
        for i in self.active:
            job=self.instances[i][1]; age=(self.t-self.started[i])*self.args.slot_seconds
            e=job.energy_joules(age,age+self.args.slot_seconds); joules+=e
            self.observed[i].append(e/self.args.slot_seconds)
            if age+self.args.slot_seconds>=job.duration-1e-6:
                completed.append(i)
        gpu=joules/3_600_000
        solar=float(pv)*self.args.slot_seconds/3_600_000
        grid=max(0.,gpu-solar); used=min(gpu,solar); cost=grid*float(price)
        delay=len(self.wait)*self.args.slot_seconds/3600
        newly=[i for i in self.wait if i not in self.breached and
               (self.t+1-self.instances[i][0])*self.args.slot_seconds>self.args.max_wait_minutes*60]
        self.breached.update(newly)
        self.total_cost+=cost; self.gpu_kwh+=gpu; self.pv_kwh+=used; self.grid_kwh+=grid; self.queue_hours+=delay
        for i in completed:
            del self.active[i]
            self.finished[i]=(self.started[i]-self.instances[i][0])*self.args.slot_seconds/60
        self.t+=1; self._release()
        return -cost-self.args.delay_weight*delay,len(newly)/max(1,len(self.instances)),1

    def metrics(self):
        waits=np.asarray(list(self.finished.values()))
        slowdown=[max(1.,(w*60+self.instances[i][1].duration)/max(600.,self.instances[i][1].duration))
                  for i,w in self.finished.items()]
        return {'electricity_cost_usd':self.total_cost,'gpu_energy_kwh':self.gpu_kwh,
                'grid_energy_kwh':self.grid_kwh,'pv_used_kwh':self.pv_kwh,
                'mean_wait_minutes':float(waits.mean()) if len(waits) else 0.,
                'p95_wait_minutes':float(np.quantile(waits,.95)) if len(waits) else 0.,
                'mean_bounded_slowdown':float(np.mean(slowdown)) if slowdown else 0.,
                'queue_hours':self.queue_hours,'sla_violation_rate':len(self.breached)/max(1,len(self.instances)),
                'completed':len(self.finished),'arrivals':len(self.instances),
                'voluntary_waits':self.voluntary_waits,'policy_choices':self.policy_choices,
                'elapsed_hours':self.t*self.args.slot_seconds/3600,
                'all_completed':self.done}
