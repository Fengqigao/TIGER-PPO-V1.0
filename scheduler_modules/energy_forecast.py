"""Causal short-term forecasting and renewable/price scenario loading."""
from __future__ import annotations
import hashlib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
SCENARIO_CACHE={}

def online_damped_trend_forecast(values,t,horizon,lower=None,upper=None,lookback=30):
    """Causal short-horizon baseline using only samples through index t."""
    values=np.asarray(values,float); t=min(max(0,int(t)),len(values)-1); horizon=max(1,int(horizon))
    current=float(values[t]); hist=values[max(0,t-lookback+1):t+1]; hist=hist[np.isfinite(hist)]
    slope=float(np.polyfit(np.arange(len(hist)),hist,1)[0]) if len(hist)>=3 else 0.
    # Dampen extrapolation so a short local trend does not grow without bound.
    steps=np.arange(horizon,dtype=float); pred=current+slope*steps*np.exp(-steps/max(1.,horizon/2.))
    if lower is not None: pred=np.maximum(pred,lower)
    if upper is not None: pred=np.minimum(pred,upper)
    pred[0]=current
    return pred.astype(float)

def scenario_fingerprint(pv_power,price_kwh,interval):
    """Stable digest for the exact renewable/price source vectors."""
    h=hashlib.sha256()
    h.update(np.asarray([interval],dtype='<f8').tobytes())
    h.update(np.ascontiguousarray(pv_power,dtype='<f8').tobytes())
    h.update(np.ascontiguousarray(price_kwh,dtype='<f8').tobytes())
    return h.hexdigest()

def load_scenario_sources(args,capacity_w):
    key=(str(args.pv_csv),str(args.price_profile_csv),str(args.renewable_csv),args.price_profile,args.season,args.pv_capacity_kw,args.capacity_gpus,args.scenario_seed)
    if key in SCENARIO_CACHE: return SCENARIO_CACHE[key]
    if args.pv_csv:
        pv=pd.read_csv(args.pv_csv,skiprows=2,low_memory=False)
        required={'Year','Month','Day','Hour','Minute','GHI'}
        if not required.issubset(pv.columns): raise SystemExit(f'NSRDB file missing columns {sorted(required-set(pv.columns))}')
        pv['timestamp']=pd.to_datetime(dict(year=pv.Year,month=pv.Month,day=pv.Day,hour=pv.Hour,minute=pv.Minute),errors='coerce')
        season_months={'spring':[3,4,5],'summer':[6,7,8],'autumn':[9,10,11],'winter':[12,1,2]}
        if args.season!='all':
            pv=pv[pv.timestamp.dt.month.isin(season_months[args.season])].copy()
            if args.season=='winter':
                # Treat winter as a continuous seasonal block: December, then January and February.
                pv['_season_order']=pv.timestamp.dt.month.map({12:0,1:1,2:2})
                pv=pv.sort_values(['_season_order','timestamp'],kind='stable').drop(columns='_season_order')
            if pv.empty: raise SystemExit(f'No NSRDB records found for season {args.season}.')
        ghi=pd.to_numeric(pv.GHI,errors='coerce').clip(lower=0).interpolate(limit_direction='both').to_numpy(float)
        pv_cap_kw=args.pv_capacity_kw if args.pv_capacity_kw is not None else capacity_w/1000.
        if args.pv_capacity_kw is None: print(f'PV capacity assumption: {pv_cap_kw:.2f} kW (equal to configured GPU peak power); override with --pv-capacity-kw.',flush=True)
        pv_power=np.clip(ghi/1000.,0,1)*pv_cap_kw*1000.
        if args.price_profile_csv:
            pr=pd.read_csv(args.price_profile_csv); hcol='Hour' if 'Hour' in pr else 'Step'; hours=pd.to_numeric(pr[hcol],errors='coerce').to_numpy(float)
            cols={s:f'{s}_{args.price_profile}' for s in ['Spring','Summer','Autumn','Winter']}
            missing=[c for c in cols.values() if c not in pr]
            if missing: raise SystemExit(f'Price CSV missing columns {missing}; select average or typical profile.')
            lookup={s:dict(zip(hours,pd.to_numeric(pr[c],errors='coerce').to_numpy(float))) for s,c in cols.items()}
            months=pv.timestamp.dt.month.to_numpy(); seasons=np.select([np.isin(months,[3,4,5]),np.isin(months,[6,7,8]),np.isin(months,[9,10,11])],['Spring','Summer','Autumn'],default='Winter')
            tod=pv.timestamp.dt.hour.to_numpy(float)+pv.timestamp.dt.minute.to_numpy(float)/60.; vals=[]
            for season,hour in zip(seasons,tod): vals.append(lookup[season].get(round(hour*2)/2,0.))
            price_kwh=np.asarray(vals,float)/1000. # source values are USD/MWh
        else: price_kwh=np.zeros(len(pv_power),float)
        interval=1800
    elif args.renewable_csv:
        d=pd.read_csv(args.renewable_csv); col='renewable_power_W' if 'renewable_power_W' in d else 'renewable_fraction'; vals=pd.to_numeric(d[col],errors='coerce').dropna().to_numpy(float)
        if not len(vals): raise SystemExit('Renewable input has no numeric values.')
        if col=='renewable_fraction': vals=np.clip(vals,0,1)*capacity_w
        pv_power=vals; price_kwh=np.zeros(len(vals),float); interval=args.slot_seconds
    else:
        interval=60; pv_power=np.zeros(1440,float); cloud=1.; rng=np.random.default_rng(args.scenario_seed)
        for i in range(len(pv_power)):
            hour=i/60.; solar=max(0.,np.sin(np.pi*(hour-6)/12)); cloud=.9*cloud+.1*float(rng.uniform(.6,1)) if rng.random()>.06 else float(rng.uniform(.25,.7)); pv_power[i]=capacity_w*.75*solar*cloud
        price_kwh=np.zeros(len(pv_power),float)
    if len(price_kwh)!=len(pv_power): raise SystemExit('PV and price scenario lengths do not align.')
    SCENARIO_CACHE[key]=(np.asarray(pv_power,float),np.asarray(price_kwh,float),interval)
    return SCENARIO_CACHE[key]

class QuantileGRUForecaster(nn.Module):
    """Direct multi-step GRU forecaster with ordered 10th/50th/90th quantiles."""
    def __init__(self,lookback=60,horizon=60,hidden=32,nonnegative=True):
        super().__init__(); self.lookback=int(lookback); self.horizon=int(horizon); self.nonnegative=bool(nonnegative)
        self.gru=nn.GRU(1,hidden,batch_first=True); self.head=nn.Linear(hidden,self.horizon*3)
    def forward(self,x):
        _,h=self.gru(x); raw=self.head(h[-1]).reshape(-1,self.horizon,3)
        if self.nonnegative:
            low=torch.nn.functional.softplus(raw[:,:,0]); med=low+torch.nn.functional.softplus(raw[:,:,1]); high=med+torch.nn.functional.softplus(raw[:,:,2])
        else:
            med=raw[:,:,1]; low=med-torch.nn.functional.softplus(raw[:,:,0]); high=med+torch.nn.functional.softplus(raw[:,:,2])
        return torch.stack([low,med,high],dim=-1)

class TrainedQuantileForecaster:
    def __init__(self,model,scale,lookback,horizon,radius,nonnegative=True,blend=None):
        self.model=model.eval(); self.scale=float(scale); self.lookback=int(lookback); self.horizon=int(horizon); self.radius=np.asarray(radius,float); self.nonnegative=bool(nonnegative)
        self.blend=np.ones(self.horizon,float) if blend is None else np.asarray(blend,float)
        if len(self.blend)!=self.horizon: raise ValueError('Forecast blend length must match model horizon.')
    def predict_native(self,history):
        hist=np.asarray(history,float); hist=hist[np.isfinite(hist)]
        if len(hist)==0: hist=np.zeros(1,float)
        x=np.zeros(self.lookback,np.float32); take=min(len(hist),self.lookback); x[-take:]=hist[-take:]/self.scale
        with torch.no_grad(): q=self.model(torch.from_numpy(x[None,:,None])).squeeze(0).numpy()
        low=q[:,0]*self.scale-self.radius*self.scale; med=q[:,1]*self.scale; high=q[:,2]*self.scale+self.radius*self.scale
        shift=self.blend*(float(hist[-1])-med); low=low+shift; med=med+shift; high=high+shift
        if self.nonnegative: low=np.maximum(0.,low); med=np.maximum(0.,med); high=np.maximum(0.,high)
        low=np.minimum(low,med); high=np.maximum(high,med)
        return low,med,high
    def predict_slots(self,history,steps,source_interval_seconds,slot_seconds,origin_phase_seconds=0.):
        """Interpolate native-cadence quantiles onto simulator slots without future inputs."""
        steps=max(0,int(steps));
        if steps==0: return np.zeros(0),np.zeros(0),np.zeros(0)
        hist=np.asarray(history,float); hist=hist[np.isfinite(hist)]; current=float(hist[-1]) if len(hist) else 0.
        low,med,high=self.predict_native(hist); xp=np.arange(self.horizon+1,dtype=float)*float(source_interval_seconds)
        targets=float(origin_phase_seconds)+np.arange(1,steps+1,dtype=float)*float(slot_seconds)
        def interp(values): return np.interp(targets,xp,np.r_[current,values])
        lo,md,hi=interp(low),interp(med),interp(high)
        if self.nonnegative: lo=np.maximum(0.,lo); md=np.maximum(0.,md); hi=np.maximum(0.,hi)
        return np.minimum(lo,md),md,np.maximum(hi,md)

class ConstantQuantileForecaster:
    """Deterministic forecaster for a constant input series (for example zero price)."""
    def __init__(self,value,lookback,horizon,nonnegative): self.value=float(value); self.lookback=int(lookback); self.horizon=int(horizon); self.nonnegative=bool(nonnegative)
    def predict_native(self,history):
        q=np.full(self.horizon,self.value,float); return q.copy(),q.copy(),q.copy()
    def predict_slots(self,history,steps,source_interval_seconds,slot_seconds,origin_phase_seconds=0.):
        hist=np.asarray(history,float); value=float(hist[-1]) if len(hist) else self.value
        q=np.full(max(0,int(steps)),value,float); return q.copy(),q.copy(),q.copy()

def _fit_quantile_forecaster(series,args,name,step_seconds,fit_fraction,calibration_fraction,nonnegative,lookback_minutes=None):
    series=np.asarray(series,float); series=series[np.isfinite(series)]
    lookback_minutes=float(args.forecast_lookback_minutes if lookback_minutes is None else lookback_minutes)
    lookback=max(2,int(np.ceil(lookback_minutes*60/step_seconds)))
    horizon=max(1,int(np.ceil((float(args.forecast_minutes)*60+step_seconds)/step_seconds)))
    fit_end=int(len(series)*fit_fraction); calibration_end=int(len(series)*(fit_fraction+calibration_fraction))
    if len(series)<lookback+horizon+32 or fit_end<=lookback+horizon:
        print(f'{name} GRU forecaster unavailable: only {len(series)} native samples.',flush=True); return None
    if float(np.nanstd(series[:fit_end]))<1e-10:
        value=float(np.nanmedian(series[:fit_end])); print(f'{name} series is constant; using a deterministic interval.',flush=True)
        return ConstantQuantileForecaster(value,lookback,horizon,nonnegative)
    if nonnegative:
        scale=max(float(np.quantile(np.maximum(series[:fit_end],0.),.995))*1.25,1.)
    else:
        scale=max(abs(float(np.quantile(series[:fit_end],.005))),abs(float(np.quantile(series[:fit_end],.995))),1e-6)
    sample_step=max(1,int(getattr(args,'forecast_sample_step',5)))
    origins=np.arange(lookback,fit_end-horizon+1,sample_step,dtype=int)
    if len(origins)>5000: origins=np.random.default_rng(args.seed).choice(origins,5000,replace=False); origins.sort()
    if len(origins)<16: print(f'{name} GRU forecaster unavailable: only {len(origins)} training windows.',flush=True); return None
    x=np.stack([series[o-lookback:o]/scale for o in origins]).astype(np.float32)
    y=np.stack([series[o:o+horizon]/scale for o in origins]).astype(np.float32)
    torch.manual_seed(int(args.seed)); model=QuantileGRUForecaster(lookback,horizon,int(getattr(args,'forecast_hidden',32)),nonnegative)
    ds=TensorDataset(torch.from_numpy(x[:,:,None]),torch.from_numpy(y)); loader=DataLoader(ds,batch_size=64,shuffle=True)
    opt=torch.optim.Adam(model.parameters(),lr=float(getattr(args,'forecast_learning_rate',1e-3)))
    qs=torch.tensor([.1,.5,.9],dtype=torch.float32).view(1,1,3)
    for ep in range(max(1,int(getattr(args,'forecast_epochs',3)))):
        model.train(); losses=[]
        for xb,yb in loader:
            pred=model(xb); err=yb[:,:,None]-pred; loss=torch.maximum(qs*err,(qs-1)*err).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); losses.append(float(loss.detach()))
        print(f'  {name} GRU quantile epoch {ep+1}/{args.forecast_epochs}: pinball={np.mean(losses):.5f}',flush=True)
    # Calibration is chronological and never sees the RL evaluation tail.
    stride=max(1,horizon//2); cal_origins=np.arange(max(lookback,fit_end),calibration_end-horizon+1,stride,dtype=int)
    if len(cal_origins)>512: cal_origins=cal_origins[-512:]
    cal_predictions=[]; cal_targets=[]; cal_baselines=[]; model.eval()
    with torch.no_grad():
        for o in cal_origins:
            xb=torch.from_numpy((series[o-lookback:o]/scale).astype(np.float32))[None,:,None]
            cal_predictions.append(model(xb).squeeze(0).numpy())
            cal_targets.append(series[o:o+horizon]/scale)
            cal_baselines.append(series[o-1]/scale)
    blend=np.zeros(horizon,float)
    if cal_predictions:
        cp=np.stack(cal_predictions); cy=np.stack(cal_targets); cb=np.asarray(cal_baselines)[:,None]
        candidates=np.linspace(0.,1.,11)
        for j in range(horizon):
            errors=[np.mean(np.abs((1.-a)*cp[:,j,1]+a*cb[:,0]-cy[:,j])) for a in candidates]
            blend[j]=float(candidates[int(np.argmin(errors))])
        shifted=cp[:,:,1]+blend[None,:]*(cb-cp[:,:,1])
        lower=cp[:,:,0]+shifted-cp[:,:,1]; upper=cp[:,:,2]+shifted-cp[:,:,1]
        scores=np.maximum(np.maximum(lower-cy,cy-upper),0.)
        radius=np.quantile(scores,.8,axis=0)
    else:
        radius=np.zeros(horizon,float)
    print(f'  {name} GRU trained on {len(origins)} windows; calibration windows={len(cal_origins)}; native step={step_seconds}s.',flush=True)
    return TrainedQuantileForecaster(model,scale,lookback,horizon,radius,nonnegative,blend)

def _job_power_slots(row,slot_seconds):
    """Convert one complete-job power trace to per-GPU simulator-slot means."""
    curve=np.asarray(row.power_curve_W,np.float32)
    duration=max(1.,float(row.sim_duration_s)); ng=max(1,int(row.n_gpu))
    nslots=max(1,int(np.ceil(duration/slot_seconds)))
    out=np.zeros(nslots,np.float32)
    for k in range(nslots):
        elapsed=k*slot_seconds; active_s=max(0.,min(float(slot_seconds),duration-elapsed))
        if active_s<=0 or not len(curve): continue
        lo=min(len(curve)-1,int(np.floor(elapsed/duration*len(curve))))
        hi=min(len(curve),max(lo+1,int(np.ceil((elapsed+active_s)/duration*len(curve)))))
        out[k]=float(np.mean(curve[lo:hi]))/ng*active_s/slot_seconds
    return out

def train_running_power_forecaster(jobs,args):
    """Train one causal forecaster shared across jobs, on per-job (not aggregate) traces.

    Job traces are split by job before windows are made, so calibration examples
    never come from a trace used to fit the model. The model predicts per-GPU
    power; the simulator applies it independently to each active job and sums.
    """
    d=jobs.sort_values(['arrival_ts','job_id'],kind='stable')
    if d.empty: return None
    lookback=max(2,int(np.ceil(float(args.forecast_lookback_minutes)*60/args.slot_seconds)))
    horizon=max(1,int(np.ceil(float(args.forecast_minutes)*60/args.slot_seconds)))
    # Keep jobs disjoint across fitting, interval calibration, and final validation.
    # The validation jobs must not also be used to set the conformal radius.
    if len(d)<3:
        fit_rows=list(d.itertuples(index=False)); cal_rows=[]; eval_rows=[]
    else:
        fit_end=max(1,min(len(d)-2,int(len(d)*.70)))
        cal_end=max(fit_end+1,min(len(d)-1,int(len(d)*.85)))
        fit_rows=list(d.iloc[:fit_end].itertuples(index=False))
        cal_rows=list(d.iloc[fit_end:cal_end].itertuples(index=False))
        eval_rows=list(d.iloc[cal_end:].itertuples(index=False))
    fit_sequences=[_job_power_slots(r,args.slot_seconds) for r in fit_rows]
    positive=np.concatenate([s for s in fit_sequences if len(s)]) if any(len(s) for s in fit_sequences) else np.zeros(0)
    if len(positive)<16: print('Running-task GRU unavailable: too few per-job power slots.',flush=True); return None
    scale=max(float(np.quantile(np.maximum(positive,0.),.995))*1.25,1.)
    sample_step=max(1,int(getattr(args,'forecast_sample_step',5)))
    def windows(rows):
        xs=[]; ys=[]; masks=[]
        for r in rows:
            seq=_job_power_slots(r,args.slot_seconds)/scale
            for origin in range(1,len(seq),sample_step):
                x=np.zeros(lookback,np.float32); hist=seq[max(0,origin-lookback):origin]
                x[-len(hist):]=hist
                y=np.zeros(horizon,np.float32); mask=np.zeros(horizon,np.float32)
                target=seq[origin:min(len(seq),origin+horizon)]
                y[:len(target)]=target; mask[:len(target)]=1.
                xs.append(x); ys.append(y); masks.append(mask)
        if not xs:
            return (np.zeros((0,lookback),np.float32),np.zeros((0,horizon),np.float32),
                    np.zeros((0,horizon),np.float32))
        return np.stack(xs),np.stack(ys),np.stack(masks)
    x,y,ymask=windows(fit_rows)
    if len(x)<16: print(f'Running-task GRU unavailable: only {len(x)} per-job windows.',flush=True); return None
    torch.manual_seed(int(args.seed)); model=QuantileGRUForecaster(lookback,horizon,int(getattr(args,'forecast_hidden',32)),True)
    ds=TensorDataset(torch.from_numpy(x[:,:,None]),torch.from_numpy(y),torch.from_numpy(ymask)); loader=DataLoader(ds,batch_size=64,shuffle=True)
    opt=torch.optim.Adam(model.parameters(),lr=float(getattr(args,'forecast_learning_rate',1e-3)))
    qs=torch.tensor([.1,.5,.9],dtype=torch.float32).view(1,1,3)
    for ep in range(max(1,int(getattr(args,'forecast_epochs',3)))):
        model.train(); losses=[]
        for xb,yb,mb in loader:
            pred=model(xb); err=yb[:,:,None]-pred
            losses_by_value=torch.maximum(qs*err,(qs-1)*err)
            loss=(losses_by_value*mb[:,:,None]).sum()/mb.sum().clamp_min(1.)/3.
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); losses.append(float(loss.detach()))
        print(f'  running-task GRU quantile epoch {ep+1}/{args.forecast_epochs}: pinball={np.mean(losses):.5f}',flush=True)
    cx,cy,cmask=windows(cal_rows); cal_scores=[[] for _ in range(horizon)]; model.eval()
    if len(cx)>512:
        keep=np.linspace(0,len(cx)-1,512).astype(int); cx,cy,cmask=cx[keep],cy[keep],cmask[keep]
    if len(cx):
        with torch.no_grad():
            cal_pred=np.concatenate([model(torch.from_numpy(cx[i:i+128,:,None])).numpy() for i in range(0,len(cx),128)],axis=0)
        candidates=np.linspace(0.,1.,11); blend=np.zeros(horizon,float); cal_base=cx[:,-1]
        for j in range(horizon):
            valid=cmask[:,j].astype(bool)
            if not valid.any(): continue
            errors=[np.mean(np.abs((1.-a)*cal_pred[valid,j,1]+a*cal_base[valid]-cy[valid,j])) for a in candidates]
            blend[j]=float(candidates[int(np.argmin(errors))])
        shifted=cal_pred[:,:,1]+blend[None,:]*(cal_base[:,None]-cal_pred[:,:,1])
        cal_low=cal_pred[:,:,0]+shifted-cal_pred[:,:,1]; cal_high=cal_pred[:,:,2]+shifted-cal_pred[:,:,1]
        cal_scores=np.maximum(np.maximum(cal_low-cy,cy-cal_high),0.)
        radius=np.asarray([np.quantile(cal_scores[cmask[:,j].astype(bool),j],.8) if cmask[:,j].any() else 0. for j in range(horizon)],float)
    else:
        blend=np.zeros(horizon,float); radius=np.zeros(horizon,float)
    forecaster=TrainedQuantileForecaster(model,scale,lookback,horizon,radius,True,blend)
    # Independent job-level validation. Each target is scored only while its job
    # is still active; padded post-completion slots are excluded.
    vx,vy,vmask=windows(eval_rows); metrics={}
    if len(vx):
        pred_chunks=[]
        with torch.no_grad():
            for start in range(0,len(vx),512):
                pred_chunks.append(model(torch.from_numpy(vx[start:start+512,:,None])).numpy())
        pred=np.concatenate(pred_chunks,axis=0)
        shift=blend[None,:]*(vx[:,-1,None]-pred[:,:,1])
        pred=(pred+shift[:,:,None])*scale
        actual=vy*scale
        for minutes in (1,5,15,30,60):
            j=max(1,int(round(minutes*60/args.slot_seconds)))-1
            if j>=horizon: continue
            valid=vmask[:,j].astype(bool)
            if not valid.any(): continue
            err=np.abs(pred[valid,j,1]-actual[valid,j])
            persistence=np.abs(vx[valid,-1]*scale-actual[valid,j])
            lower=pred[valid,j,0]-radius[j]*scale
            upper=pred[valid,j,2]+radius[j]*scale
            target=actual[valid,j]
            metrics[f'mae_running_power_W_{minutes}m']=float(err.mean())
            metrics[f'persistence_mae_running_power_W_{minutes}m']=float(persistence.mean())
            metrics[f'coverage_running_power_W_{minutes}m']=float(np.mean((target>=lower)&(target<=upper)))
            metrics[f'interval_width_running_power_W_{minutes}m']=float(np.mean(upper-lower))
            metrics[f'n_running_power_W_{minutes}m']=int(valid.sum())
    forecaster.validation_metrics=metrics
    print(f'  Running-task GRU trained on {len(x)} per-job windows from {len(fit_rows)} jobs; calibrated on {len(cx)} windows from {len(cal_rows)} jobs; independently validated on {len(vx)} windows from {len(eval_rows)} jobs.',flush=True)
    return forecaster

def _evaluate_energy_forecaster(forecaster,series,name,eval_start,source_interval):
    """Score direct native-cadence forecasts on the untouched chronological tail."""
    values=np.asarray(series,float); metrics={}
    for minutes in (30,60):
        steps=max(1,int(round(minutes*60/source_interval)))
        out_index=steps-1
        if out_index>=forecaster.horizon: continue
        actuals=[]; medians=[]; lowers=[]; uppers=[]; persistence=[]
        for origin in range(max(0,int(eval_start)-1),len(values)-steps):
            lo,med,hi=forecaster.predict_native(values[max(0,origin-forecaster.lookback+1):origin+1])
            actuals.append(values[origin+steps]); medians.append(med[out_index])
            lowers.append(lo[out_index]); uppers.append(hi[out_index]); persistence.append(values[origin])
        if not actuals: continue
        actual=np.asarray(actuals); median=np.asarray(medians); lower=np.asarray(lowers); upper=np.asarray(uppers)
        prefix=f'{name}_{minutes}m'
        metrics[f'mae_{prefix}']=float(np.mean(np.abs(median-actual)))
        metrics[f'persistence_mae_{prefix}']=float(np.mean(np.abs(np.asarray(persistence)-actual)))
        metrics[f'coverage_{prefix}']=float(np.mean((actual>=lower)&(actual<=upper)))
        metrics[f'interval_width_{prefix}']=float(np.mean(upper-lower))
        metrics[f'n_{prefix}']=int(len(actual))
    return metrics

def train_scenario_forecasters(pv_power,price_kwh,args,source_interval):
    """Fit PV/price quantile GRUs on an early scenario block and reserve a later test tail."""
    fit_fraction=float(getattr(args,'forecast_train_fraction',.7)); cal_fraction=float(getattr(args,'forecast_calibration_fraction',.1))
    if not 0.<fit_fraction<1. or not 0.<cal_fraction<1. or fit_fraction+cal_fraction>=1.:
        raise ValueError('Forecast train and calibration fractions must be positive and sum to less than one.')
    eval_start=int(len(pv_power)*(fit_fraction+cal_fraction))
    if len(pv_power)!=len(price_kwh) or eval_start>=len(pv_power)-1:
        raise ValueError('Energy scenario is too short for a held-out forecasting block.')
    energy_lookback_minutes=max(float(args.forecast_lookback_minutes),float(getattr(args,'forecast_energy_lookback_hours',24))*60.)
    max_lookback_slots=max(2,int(len(pv_power)*fit_fraction*.5))
    energy_lookback_minutes=min(energy_lookback_minutes,max_lookback_slots*source_interval/60.)
    pv_model=_fit_quantile_forecaster(pv_power,args,'PV',source_interval,fit_fraction,cal_fraction,True,energy_lookback_minutes)
    price_model=_fit_quantile_forecaster(price_kwh,args,'price',source_interval,fit_fraction,cal_fraction,False,energy_lookback_minutes)
    if pv_model is None or price_model is None: raise ValueError('PV/price scenario is too short to train quantile GRU forecasters.')
    pv_model.validation_metrics=_evaluate_energy_forecaster(pv_model,pv_power,'pv_power',eval_start,source_interval)
    price_model.validation_metrics=_evaluate_energy_forecaster(price_model,price_kwh,'price',eval_start,source_interval)
    print(f'PV/price forecast split: train=[0,{int(len(pv_power)*fit_fraction)}), calibration=[{int(len(pv_power)*fit_fraction)},{eval_start}), evaluation=[{eval_start},{len(pv_power)}).',flush=True)
    return pv_model,price_model,eval_start
