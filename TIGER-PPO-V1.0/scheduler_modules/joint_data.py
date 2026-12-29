"""Chronological job banks and paired synthetic workloads for joint scheduling."""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .energy_forecast import load_scenario_sources, scenario_fingerprint


@dataclass
class Job:
    template_id: str
    family: str
    model: str
    gpus: int
    duration: float
    submitted: float
    power: np.ndarray  # aggregate watts; simulator/labels/history-bank only
    completed: float | None = None  # Slurm clock; raw telemetry may have a clock offset
    gpu_history: np.ndarray | None = None  # [progress, GPU, 9], private full-history data

    def __post_init__(self):
        self.power = np.asarray(self.power, dtype=np.float32)
        if not len(self.power) or not np.isfinite(self.power).all():
            raise ValueError(f"Invalid power trace: {self.template_id}")
        self.power = np.maximum(self.power, 0)
        self.integral = np.r_[0., np.cumsum(self.power, dtype=np.float64)]

    def energy_joules(self, lo, hi):
        """Exact integral of the piecewise-constant replay curve, in seconds."""
        n = len(self.power)
        x = np.clip(np.asarray([lo, hi]) / self.duration * n, 0, n)
        ix = np.minimum(x.astype(np.int64), n-1)
        y = self.integral[ix] + (x-ix)*self.power[ix]
        return float((y[1] - y[0]) * self.duration / n)

    def profile(self, bins):
        edges = np.linspace(0, self.duration, bins + 1)
        return np.asarray([self.energy_joules(a, b) / (b-a) / self.gpus
                           for a, b in zip(edges[:-1], edges[1:])], np.float32)

    @property
    def completion_time(self):
        return self.completed if self.completed is not None else self.submitted+self.duration


RAW_SCHEMA='joint_raw_gpu_history_v2'
HISTORY_FEATURES=['utilization','power','memory','util_std','power_std','low_util_fraction',
                  'util_coverage','memory_coverage','power_coverage']


def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def _number(row, name):
    return pd.to_numeric(row.get(name,np.nan),errors='coerce')


def _truth(value):
    return str(value).strip().lower() in ('true','1','yes')


def raw_signature(args):
    return {'completion_policy':'slurm_completed_only',
            **{k:getattr(args,k) for k in ('capacity_gpus','raw_bin_seconds','raw_max_gap_seconds',
            'min_seconds','min_coverage','max_jobs','profile_bins')}}


def _integrate_device(times, powers, edges, max_gap):
    """Integrate observed piecewise-constant watts and valid seconds separately.

    Long gaps are not interpolated and are not removed from the timeline.
    """
    starts=times[:-1]; ends=np.minimum(times[1:],starts+max_gap)
    lengths=ends-starts
    prefix_e=np.r_[0.,np.cumsum(lengths*powers[:-1],dtype=np.float64)]
    prefix_t=np.r_[0.,np.cumsum(lengths,dtype=np.float64)]
    idx=np.searchsorted(starts,edges,side='right')-1
    safe=idx.clip(0,len(starts)-1)
    partial=np.minimum(np.maximum(edges-starts[safe],0.),lengths[safe])
    e=prefix_e[safe]+partial*powers[safe]
    t=prefix_t[safe]+partial
    e=np.where(idx<0,0.,e); t=np.where(idx<0,0.,t)
    return np.diff(e),np.diff(t)


def read_raw_trace(files, bin_seconds, max_gap_seconds, min_coverage, profile_bins=64):
    devices=[]; invalid=0
    for path in files:
        optional=('utilization_gpu_pct','memory_used_MiB')
        frame=pd.read_csv(path,usecols=lambda c:c in ('timestamp','gpu_index','power_draw_W',*optional),low_memory=False)
        required={'timestamp','gpu_index','power_draw_W'}
        if not required.issubset(frame.columns):
            raise ValueError(f'Missing telemetry columns in {path.name}: {sorted(required-set(frame))}')
        for col in required:
            frame[col]=pd.to_numeric(frame[col],errors='coerce')
        for col in optional:
            frame[col]=pd.to_numeric(frame[col],errors='coerce') if col in frame else np.nan
        good=np.isfinite(frame[list(required)]).all(axis=1)&(frame.power_draw_W>=0)
        invalid+=int((~good).sum()); frame=frame[good]
        for gpu,group in frame.groupby('gpu_index',sort=True):
            group=group.groupby('timestamp',sort=True)[['power_draw_W',*optional]].mean()
            times=group.index.to_numpy(float); power=group.power_draw_W.to_numpy(float)
            if len(times)<2:
                raise ValueError(f'Device has fewer than two valid samples: {path.name}:{gpu}')
            if float(gpu)!=int(gpu): raise ValueError('Non-integral GPU index.')
            devices.append((times,power,float(np.median(np.diff(times))),group))
    if not devices: raise ValueError('No valid GPU telemetry.')
    start=max(t[0] for t,_,_,_ in devices); end=min(t[-1] for t,_,_,_ in devices)
    if end<=start: raise ValueError('GPU devices have no common observed interval.')
    duration=end-start
    # Equal-width bins preserve the full wall-clock span, including gaps. Job's
    # replay integral can therefore use duration / number_of_bins without time warping.
    n=max(1,int(np.ceil(duration/bin_seconds)))
    edges=np.linspace(start,end,n+1); widths=np.diff(edges)
    aggregate=np.zeros(n,np.float64); coverage=[]; cadence=[]
    progress_edges=np.linspace(start,end,profile_bins+1)
    progress_widths=np.diff(progress_edges)
    histories=[]
    for times,power,dt,group in devices:
        gap=max_gap_seconds if max_gap_seconds>0 else max(5.,3*dt)
        energy,covered=_integrate_device(times,power,edges,gap)
        fraction=float(covered.sum()/duration); coverage.append(fraction); cadence.append(dt)
        if fraction<min_coverage:
            raise ValueError(f'Power coverage {fraction:.4f} below {min_coverage:.4f}.')
        if np.any(covered < widths*.5):
            raise ValueError('A time bin has less than 50% observed power; refusing to bridge the gap.')
        # Partial missing coverage is explicitly estimated from that bin's
        # observed mean; the coverage thresholds above bound this imputation.
        aggregate+=energy/covered
        # Per-device progress features use the same wall clock. Missing optional
        # utilization/memory are zero-filled WITH explicit coverage features.
        pe,pc=_integrate_device(times,power,progress_edges,gap)
        p2,_=_integrate_device(times,power**2,progress_edges,gap)
        pmean=pe/np.maximum(pc,1e-9)
        u=group.utilization_gpu_pct.to_numpy(float)
        mem=group.memory_used_MiB.to_numpy(float)
        def observed_moments(values, predicate=None):
            valid=np.isfinite(values)&(values>=0)
            v=np.where(valid,values,0.)
            if predicate is not None: v=np.where(valid,predicate(values),0.)
            value,_=_integrate_device(times,v,progress_edges,gap)
            count,_=_integrate_device(times,valid.astype(float),progress_edges,gap)
            return value/np.maximum(count,1e-9),count
        umean,uc=observed_moments(u)
        u2,_=observed_moments(np.where(np.isfinite(u)&(u>=0),u**2,np.nan))
        mmean,mc=observed_moments(mem)
        low,_=observed_moments(u,lambda v:(v<10).astype(float))
        histories.append(np.stack([umean/100,pmean/350,mmean/32768,
            np.sqrt(np.maximum(0,u2-umean**2))/100,
            np.sqrt(np.maximum(0,p2/np.maximum(pc,1e-9)-pmean**2))/350,
            low,uc/progress_widths,mc/progress_widths,pc/progress_widths],-1))
    return aggregate.astype(np.float32),duration,len(devices),{
        'raw_start':start,'raw_end':end,'power_coverage':min(coverage),
        'raw_cadence_median_s':float(np.median(cadence)),'power_bins':n,
        'invalid_power_rows':invalid,'time_bin_seconds_actual':duration/n,
        '_gpu_history':np.stack(histories,axis=1).astype(np.float32)}


def load_raw_jobs(args, audit_dir):
    root=Path(args.gpu_dir).resolve(); metrics=Path(args.metrics).resolve()
    if not root.is_dir(): raise ValueError(f'GPU directory does not exist: {root}')
    frame=pd.read_csv(metrics,dtype={'job_id':str},low_memory=False)
    if 'job_id' not in frame: raise ValueError('Job metadata requires job_id.')
    if 'slurm_state' not in frame:
        raise ValueError('Job metadata requires slurm_state to verify successful completion.')
    if frame.job_id.duplicated().any(): raise ValueError('Duplicate job IDs in metadata; resolve them explicitly.')
    if 'time_submit' in frame:
        submitted=pd.to_numeric(frame.time_submit,errors='coerce')
    elif {'slurm_start','queue_wait_s'}.issubset(frame):
        submitted=pd.to_numeric(frame.slurm_start,errors='coerce')-pd.to_numeric(frame.queue_wait_s,errors='coerce')
    else:
        raise ValueError('Metadata requires time_submit or slurm_start + queue_wait_s for chronological splitting.')
    frame=frame.assign(_submitted=submitted).sort_values(['_submitted','job_id'],kind='stable')
    known=set(frame.job_id); index={}; inventory=[]
    for path in sorted(root.rglob('gpu_*.csv')):
        match=re.match(r'^gpu_(\d+)_',path.name)
        if not match or match[1] not in known or any(x in path.stem for x in ('checkpoint_events','cluster_utilization','with_checkpoints')):
            continue
        index.setdefault(match[1],[]).append(path)
        stat=path.stat(); inventory.append((str(path.relative_to(root)),stat.st_size,stat.st_mtime_ns))
    jobs=[]; audit=[]; attempted=0
    for _,row in frame.iterrows():
        jid=str(row.job_id); record={'job_id':jid,'status':'skipped'}
        try:
            state=_number(row,'slurm_state')
            if not np.isfinite(state) or state<0 or state!=int(state):
                raise ValueError('Missing or invalid numeric slurm_state; completion cannot be verified.')
            base_state=int(state)&0xff  # Slurm packs state flags above the base state.
            record.update(slurm_state=int(state),slurm_base_state=base_state)
            if base_state!=3:  # JOB_COMPLETE
                label={4:'CANCELLED',5:'FAILED',6:'TIMEOUT'}.get(base_state,'NON_COMPLETED')
                raise ValueError(f'Excluded non-successful Slurm state: {label} ({base_state}).')
            if not np.isfinite(row._submitted) or row._submitted<=0:
                raise ValueError('Missing valid submission timestamp.')
            observed=_number(row,'observed_devices'); allocated=_number(row,'allocated_gpus')
            count=allocated if np.isfinite(allocated) else observed
            if not np.isfinite(count) or count<1 or count!=int(count):
                raise ValueError('Missing valid allocated/observed GPU count.')
            if count>args.capacity_gpus: raise ValueError('GPU request exceeds configured capacity.')
            for field in ('profile_eligible','coverage_eligible','allocated_gpu_count_matches'):
                if field in row and not _truth(row[field]): raise ValueError(f'Metadata {field} is false.')
            files=index.get(jid,[])
            if not files: raise ValueError('No matching raw GPU CSV files.')
            if args.max_jobs and attempted>=args.max_jobs:
                break
            attempted+=1
            curve,duration,gpus,quality=read_raw_trace(files,args.raw_bin_seconds,args.raw_max_gap_seconds,args.min_coverage,args.profile_bins)
            gpu_history=quality.pop('_gpu_history')
            if gpus!=int(count): raise ValueError(f'Observed {gpus} GPU devices but request is {int(count)}.')
            if duration<args.min_seconds: raise ValueError('Observed duration is below --min-seconds.')
            completed=_number(row,'slurm_end')
            completion_source='slurm_end'
            if not np.isfinite(completed):
                slurm_start=_number(row,'slurm_start')
                if not np.isfinite(slurm_start):
                    raise ValueError('No Slurm completion/start timestamp; cannot establish completed history.')
                completed=slurm_start+duration; completion_source='slurm_start_plus_observed_duration'
            if completed<row._submitted: raise ValueError('Completion precedes submission.')
            family=str(row.get('family','unknown')); model=str(row.get('model','unknown'))
            family='unknown' if family=='nan' else family; model='unknown' if model=='nan' else model
            job=Job(jid,family,model,gpus,duration,float(row._submitted),curve,float(completed),gpu_history)
            jobs.append(job)
            record.update(status='accepted',family=family,model=model,gpus=gpus,duration_s=duration,
                submitted=job.submitted,completed=job.completed,completion_source=completion_source,
                raw_files=len(files),**quality)
        except (ValueError,pd.errors.ParserError) as exc:
            record['reason']=str(exc)
        audit.append(record)
        if attempted and attempted%50==0 and record['status']=='accepted':
            print(f'raw telemetry: attempted={attempted}, accepted={len(jobs)}',flush=True)
    Path(audit_dir).mkdir(parents=True,exist_ok=True)
    pd.DataFrame(audit).to_csv(Path(audit_dir)/'raw_job_audit.csv',index=False)
    if len(jobs)<10:
        raise ValueError(f'Only {len(jobs)} usable raw jobs. See raw_job_audit.csv; at least ten are required.')
    signature={'schema':RAW_SCHEMA,'processing':raw_signature(args),
        'metrics_sha256':file_sha256(metrics),'raw_directory':str(root),
        'raw_inventory_sha256':hashlib.sha256(json.dumps(inventory,ensure_ascii=False).encode()).hexdigest(),
        'raw_inventory_note':'relative paths, byte sizes, mtimes; not a hash of all raw CSV contents',
        'aggregation':'time-weighted observed mean; equal-width wall-clock bins; no gap compression',
        'history_features':HISTORY_FEATURES}
    print(f'Loaded {len(jobs)} jobs directly from raw telemetry; no legacy cache read.',flush=True)
    return jobs,signature


def export_job_dataset(jobs, signature, directory):
    root=Path(directory); folder=root/'power_curves'
    if (root/'job_dataset.json').exists() or folder.exists():
        raise ValueError('Dataset output already exists; choose a new directory.')
    folder.mkdir(parents=True)
    records=[]
    for j in jobs:
        if not j.template_id.isdigit(): raise ValueError('Unsafe template ID for dataset export.')
        relative=f'power_curves/{j.template_id}.npy'; path=root/relative
        np.save(path,j.power,allow_pickle=False)
        if j.gpu_history is None: raise ValueError('GNN-GRU dataset export requires per-GPU history.')
        history_file=f'power_curves/{j.template_id}_gpu_history.npy'
        np.save(root/history_file,j.gpu_history,allow_pickle=False)
        records.append({'job_id':j.template_id,'family':j.family,'model':j.model,'n_gpu':j.gpus,
            'duration_s':j.duration,'submitted':j.submitted,'completed':j.completion_time,
            'power_file':relative,'power_sha256':file_sha256(path),
            'history_file':history_file,'history_sha256':file_sha256(root/history_file)})
    payload={'schema':RAW_SCHEMA,'source':signature,'jobs':records}
    (root/'job_dataset.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding='utf-8')


def load_job_dataset(directory,args):
    root=Path(directory).resolve(); manifest=root/'job_dataset.json'
    payload=json.loads(manifest.read_text(encoding='utf-8'))
    if payload.get('schema')!=RAW_SCHEMA:
        raise ValueError('Dataset lacks the new per-GPU history schema. Rebuild from raw CSV for GNN-GRU.')
    if payload['source']['processing']!=raw_signature(args):
        raise ValueError('Raw-processing settings or successful-completion policy differ from this dataset; rebuild from raw CSV with current settings.')
    jobs=[]
    for r in payload['jobs']:
        path=(root/r['power_file']).resolve()
        if root not in path.parents: raise ValueError('Power file escapes the dataset directory.')
        if file_sha256(path)!=r['power_sha256']: raise ValueError(f'Power file changed: {path}')
        power=np.load(path,allow_pickle=False)
        if power.ndim!=1: raise ValueError('Dataset power traces must be one-dimensional.')
        history_path=(root/r['history_file']).resolve()
        if root not in history_path.parents: raise ValueError('History file escapes the dataset directory.')
        if file_sha256(history_path)!=r['history_sha256']: raise ValueError(f'History file changed: {history_path}')
        history=np.load(history_path,allow_pickle=False)
        if history.shape!=(args.profile_bins,int(r['n_gpu']),len(HISTORY_FEATURES)) or not np.isfinite(history).all():
            raise ValueError('Invalid per-GPU history shape or values.')
        jobs.append(Job(str(r['job_id']),r['family'],r['model'],int(r['n_gpu']),
                        float(r['duration_s']),float(r['submitted']),power,float(r['completed']),history))
    if len({j.template_id for j in jobs})!=len(jobs): raise ValueError('Duplicate job IDs in dataset.')
    jobs.sort(key=lambda j:(j.submitted,j.template_id))
    return jobs,{**payload['source'],'dataset_manifest_sha256':file_sha256(manifest)}


def _chronological_split(jobs, fractions):
    """History, training, validation, test; no job crosses any boundary.

    History must have COMPLETED before the first training submission. This bank
    stays fixed across all experiments; synthetic arrivals do not alter it.
    """
    if len(fractions) != 4 or min(fractions) <= 0 or not np.isclose(sum(fractions), 1):
        raise ValueError('Four positive job split fractions must sum to one.')
    jobs=sorted(jobs,key=lambda j:(j.submitted,j.template_id))
    cuts = (np.cumsum(fractions)[:-1] * len(jobs)).astype(int)
    groups = [list(x) for x in np.split(np.asarray(jobs, dtype=object), cuts)]
    if any(not g for g in groups):
        raise ValueError('Not enough jobs for four chronological partitions.')
    boundary = groups[1][0].submitted
    groups[0] = [j for j in groups[0] if j.completion_time <= boundary]
    if not groups[0]:
        raise ValueError('No historical job completed before the training boundary.')
    # Move tied submission timestamps to the earlier partition, never split them.
    for i in range(1, 4):
        while groups[i] and groups[i-1] and groups[i][0].submitted == groups[i-1][-1].submitted:
            groups[i-1].append(groups[i].pop(0))
    if any(not g for g in groups):
        raise ValueError('Timestamp ties left an empty chronological partition.')
    # Ties moved into history must also obey the completion restriction.
    boundary = groups[1][0].submitted
    groups[0] = [j for j in groups[0] if j.completion_time <= boundary]
    if not groups[0]:
        raise ValueError('No causally available history after timestamp grouping.')
    return dict(zip(('history', 'train', 'validation', 'test'), groups))


def split_jobs(jobs, fractions=(.4,.3,.1,.2), mode='stratified', seed=20261116,
               unseen_models=(), history_limit=0):
    """Disjoint task pools, independent from synthetic arrival order.

    Stratified mode treats the library as collected before virtual time zero;
    original submission timestamps do not influence membership. It is an offline
    trace-template benchmark, NOT prospective global chronological validation.
    """
    if len(fractions)!=4 or min(fractions)<=0 or not np.isclose(sum(fractions),1):
        raise ValueError('Four positive job split fractions must sum to one.')
    if len({j.template_id for j in jobs})!=len(jobs): raise ValueError('Job IDs must be unique before splitting.')
    if mode=='chronological':
        if unseen_models or history_limit: raise ValueError('Unseen/sparse controls require stratified splitting.')
        return _chronological_split(jobs,fractions)
    if mode!='stratified': raise ValueError(f'Unknown split mode: {mode}')
    if history_limit<0: raise ValueError('History limit must be nonnegative.')
    requested=set(unseen_models)
    missing=requested-{j.model for j in jobs}
    if missing: raise ValueError(f'Unknown hold-out model names: {sorted(missing)}')
    rng=np.random.default_rng(seed)
    pools={name:[] for name in ('history','train','validation','test')}
    held=[j for j in jobs if j.model in requested]
    pending=sorted([j for j in jobs if j.model not in requested],key=lambda j:j.template_id)
    def runtime_bucket(j):
        return int(np.searchsorted([3600.,14400.,43200.],j.duration,side='right'))
    def gpu_bucket(j):
        return int(np.searchsorted([1,2,4,8,16,32,64,128,256],j.gpus,side='left'))
    # Back off only undersized strata; reserve 2 historical peers where possible.
    keys=[lambda j:(j.model,j.gpus,runtime_bucket(j)),lambda j:(j.model,j.gpus),
          lambda j:(j.family,gpu_bucket(j)),lambda j:(j.family,),lambda j:('global',)]
    strata=[]
    for level,key in enumerate(keys):
        groups=defaultdict(list)
        for j in pending: groups[key(j)].append(j)
        pending=[]
        for _,group in sorted(groups.items(),key=lambda item:repr(item[0])):
            if len(group)>=5 or level==len(keys)-1:
                strata.append(group)
            else: pending.extend(group)
    for group in strata:
        group=[group[i] for i in rng.permutation(len(group))]
        n=len(group)
        if n>=5:
            counts=np.asarray([2,1,1,1])
            target=np.asarray(fractions)*n
            for _ in range(n-5): counts[int(np.argmax(target-counts))]+=1
            offset=0
            for name,count in zip(pools,counts):
                pools[name].extend(group[offset:offset+int(count)]);offset+=int(count)
        else:
            # Globally rare leftovers go to currently under-filled pools. No
            # duplicate is manufactured to force a stratum into four partitions.
            for j in group:
                deficits=np.asarray(fractions)*max(1,len(jobs)-len(held))-np.asarray([len(p) for p in pools.values()])
                pools[list(pools)[int(np.argmax(deficits))]].append(j)
    pools['test'].extend(held)
    if history_limit:
        limited=defaultdict(list)
        for j in pools['history']: limited[(j.model,j.gpus)].append(j)
        pools['history']=[j for _,group in sorted(limited.items()) for j in group[:history_limit]]
    if any(not p for p in pools.values()): raise ValueError('Too few tasks for nonempty disjoint partitions.')
    for p in pools.values(): p.sort(key=lambda j:j.template_id)
    return pools


class Metadata:
    """Vocabulary fitted to history+training metadata only; unknowns are explicit."""
    def __init__(self, jobs, mode='family_model'):
        self.mode = mode
        self.families = sorted({j.family for j in jobs}) if mode != 'resources' else []
        self.models = sorted({j.model for j in jobs}) if mode == 'family_model' else []
        self.dim = len(self.families) + 1 + len(self.models) + 1 + 1

    def encode(self, job):
        f = np.zeros(len(self.families)+1, np.float32)
        m = np.zeros(len(self.models)+1, np.float32)
        f[self.families.index(job.family) if job.family in self.families else -1] = 1
        m[self.models.index(job.model) if job.model in self.models else -1] = 1
        return np.r_[f, m, np.log1p(job.gpus)/8].astype(np.float32)

    def label(self, job):
        return (job.family if self.mode != 'resources' else 'unknown',
                job.model if self.mode == 'family_model' else 'unknown')


def workload(pool, reference_gpu_hours, capacity, load, hours, slot, seed,
             arrival='poisson', burst_ratio=3., burst_hours=2., max_arrivals=10000):
    """Return a full schedule, never silently truncate it to an episode job cap."""
    rng = np.random.default_rng(seed)
    rate = load * capacity / reference_gpu_hours
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError('Invalid offered-load arrival rate.')
    duration = hours * 3600
    t = 0.; releases = []
    if arrival == 'poisson':
        while True:
            t += rng.exponential(3600/rate)
            if t >= duration:
                break
            releases.append(t)
            if len(releases) > max_arrivals:
                raise ValueError('Arrival count exceeds --max-arrivals; increase it explicitly.')
    else:
        # Alternating half-period rates have arithmetic mean equal to rate.
        low = 2*rate/(1+burst_ratio); high = burst_ratio*low
        period = burst_hours*3600
        phase = rng.uniform(0, 2*period)
        while True:
            t += rng.exponential(3600/high)
            if t >= duration:
                break
            local = high if int((t+phase)//period) % 2 else low
            if rng.random() < local/high:
                releases.append(t)
            if len(releases) > max_arrivals:
                raise ValueError('Arrival count exceeds --max-arrivals.')
    ids = rng.integers(0, len(pool), size=len(releases))
    instances = [(int(np.floor(t/slot)), pool[int(i)]) for t, i in zip(releases, ids)]
    return instances, {'arrival_rate_per_hour': rate, 'arrivals': len(instances),
                       'realized_offered_load': sum(j.gpus*j.duration/3600 for _,j in instances)/(capacity*hours),
                       'unique_templates': len(set(ids.tolist())),
                       'reused_templates': len(ids)-len(set(ids.tolist())),
                       'template_sampling': 'with_replacement',
                       'workload_sha256': hashlib.sha256(repr([(t, j.template_id) for t,j in instances]).encode()).hexdigest()}


class Energy:
    """Season-specific arrays with disjoint time blocks; no cyclic wrapping."""
    def __init__(self, args, season):
        legacy = SimpleNamespace(pv_csv=args.pv_csv, price_profile_csv=args.price_profile_csv,
            renewable_csv=None, price_profile=args.price_profile, season=season,
            pv_capacity_kw=args.pv_capacity_kw, capacity_gpus=args.capacity_gpus,
            scenario_seed=args.seed)
        self.pv, self.price, self.interval = load_scenario_sources(legacy, args.capacity_gpus*200.)
        self.fingerprint = scenario_fingerprint(self.pv, self.price, self.interval)
        self.scale = max(float(np.max(self.pv[:int(.7*len(self.pv))])), 1.)
        self.price_scale = max(float(np.max(np.abs(self.price[:int(.7*len(self.price))]))), .01)
        a, b = int(.7*len(self.pv)), int(.8*len(self.pv))
        self.blocks = {'train': (0, a), 'validation': (a, b), 'test': (b, len(self.pv))}

    def choose_start(self, split, hours, drain_hours, history_steps, rng):
        lo, hi = self.blocks[split]
        lo = max(lo, history_steps)
        span = int(np.ceil((hours+drain_hours)*3600/self.interval)) + 2
        if hi-lo <= span:
            raise ValueError(f'{split} seasonal energy block is too short for {hours}h arrivals + {drain_hours}h drain. '
                             'Use a longer source, shorter training window, or explicit shorter drain.')
        return int(rng.integers(lo, hi-span+1))

    def values(self, start, times_seconds):
        ix = start + np.floor(np.asarray(times_seconds)/self.interval).astype(int)
        if np.any(ix < 0) or np.any(ix >= len(self.pv)):
            raise IndexError('Energy source exhausted; repeating a seasonal tail is prohibited.')
        return self.pv[ix], self.price[ix]

    def observation(self, start, seconds, lookback, offsets):
        coordinate = start + seconds/self.interval
        ix = int(np.floor(coordinate))
        history = self.pv[ix-lookback+1:ix+1]/self.scale
        if len(history) != lookback:
            raise ValueError('Insufficient causal PV history.')
        # Day-of-year/season labels are known calendar metadata, not future weather.
        phase = (coordinate*self.interval) % 86400 / 86400 * 2*np.pi
        future_phase = ((coordinate*self.interval+offsets) % 86400)/86400*2*np.pi
        _, prices = self.values(start, seconds+offsets)
        return {'pv_history': history.astype(np.float32),
                'calendar': np.asarray([np.sin(phase), np.cos(phase)], np.float32),
                'future_calendar': np.stack([np.sin(future_phase), np.cos(future_phase)], -1).astype(np.float32),
                'prices': prices.astype(np.float32), 'pv_scale': self.scale,
                'price_scale': self.price_scale}
