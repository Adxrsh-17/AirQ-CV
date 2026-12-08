"""Saved-prediction diagnostics only. No protected outcomes, network or model fitting."""

from collections import defaultdict
import csv
from datetime import datetime, timedelta
import gzip
from math import log
import json
from statistics import fmean
from time import perf_counter

import numpy as np

from .contract import ROOT, digest
from .v6_surface_pilot import write_csv, write_json
from .v68_inputs import OUT as V68
from .v70_sources import OUT as V70


OUT=ROOT/'experiments/AIRQ_ASTRA_V7_2_INDEPENDENT_FOLLOWUP_20261203'
HOUR=timedelta(hours=1)
MODELS=('latest_cal','local','regional','hazard','distribution')


def rows(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8',newline='') as stream:return list(csv.DictReader(stream))


def proportions(g, model):
    y=[r['onset_window']=='True' for r in g]
    p=[float(r[model]) for r in g]
    alert=[r[model+'_alert']=='True' for r in g]
    positive=sum(y); tp=sum(a and z for a,z in zip(alert,y,strict=True)); fp=sum(alert)-tp
    ratio=lambda a,b:a/b if b else None
    return dict(n=len(g),positives=positive,alerts=sum(alert),tp=tp,fp=fp,precision=ratio(tp,tp+fp),
                recall=ratio(tp,positive),fpr=ratio(fp,len(g)-positive),burden=ratio(sum(alert),len(g)),
                prevalence=ratio(positive,len(g)),brier=fmean((a-z)**2 for a,z in zip(p,y,strict=True)),
                log_loss=fmean(-log(max(1e-15,a if z else 1-a)) for a,z in zip(p,y,strict=True)))


def alarm_runs(g, method):
    current=[]; last={}; by_site=defaultdict(list)
    for r in g:
        if r[method+'_alert']=='True':by_site[r['site']].append(r)
    for site,group in by_site.items():
        for r in sorted(group,key=lambda item:item['issue']):
            t=datetime.fromisoformat(r['issue'])
            if site not in last or t-last[site]!=HOUR:
                current.append(dict(site=site,first=t,last=t,hits=0,count=0))
            head=current[-1]
            head['last']=t
            head['count']+=1
            head['hits']+=r['onset_window']=='True'
            last[site]=t
    return current


def onset(panel):
    ends=[]; series=[]
    for h in (1,3,6):
        lead=[x for x in panel if int(x['lead'])==h]
        sites=['all',*sorted({x['site'] for x in lead})]
        for site in sites:
            for group in ('all','already_active_at_issue','not_active_at_issue'):
                g=[r for r in lead if (site=='all' or r['site']==site) and
                   (group=='all' or (r['active_at_issue']=='True')==(group=='already_active_at_issue'))]
                if not g:continue
                for model in MODELS:ends.append(dict(lead=h,site=site,stratum=group,model=model,**proportions(g,model)))
        for model in MODELS:
            runs=alarm_runs(lead,model); hits=sum(r['hits']>0 for r in runs)
            series.append(dict(lead=h,method=model,station_days=len({(r['site'],r['issue'][:10]) for r in lead}),
                               runs=len(runs),runs_with_a_hit=hits,false_runs=len(runs)-hits,
                               run_precision=hits/len(runs),median_alert_steps=float(np.median([r['count'] for r in runs]))))
    write_csv(OUT/'V72_ONSET_AUDIT.csv',ends); write_csv(OUT/'V72_ALERT_RUNS.csv',series)
    return len(ends)


def intervals(panel):
    output=[]
    for lead,model in [(1,'cqr'),(1,'conditional'),(3,'conditional')]:
        p=[r for r in panel if int(r['lead'])==lead]
        for site in ['all',*sorted({r['site'] for r in p})]:
            for group in ('all','newly_elevated','already_elevated','both_below','recovery'):
                keep=[]
                for r in p:
                    if site!='all' and r['site']!=site:continue
                    latest=r['above_latest']=='True'; y=r['event']=='True'
                    state={ (False,True):'newly_elevated',(True,True):'already_elevated',
                            (False,False):'both_below',(True,False):'recovery'}[latest,y]
                    if group=='all' or state==group:keep.append(r)
                if not keep:continue
                stats=[]
                for m in ('signed',model):
                    lo,hi,y=[np.array([float(r[k]) for r in keep]) for k in (m+'_lo',m+'_hi','y')]
                    stats.append((float(np.mean((lo<=y)&(y<=hi))),float(np.mean(hi-lo)),
                                  float(np.mean(hi-lo+10*np.maximum.reduce([lo-y,y-hi,np.zeros(len(lo))])))))
                (control,w0,s0),(coverage,w1,s1)=stats
                output.append(dict(lead=lead,model=model,site=site,transition=group,n=len(keep),
                                   signed_coverage=control,coverage=coverage,signed_width=w0,width=w1,
                                   width_ratio=w1/w0,signed_winkler=s0,winkler=s1))
    write_csv(OUT/'V72_INTERVAL_STRATA.csv',output)
    return len(output)


def block_range(values, size, draws=100000, seed=7207, family=4):
    origin=datetime.fromisoformat('2019-01-01T00:00:00+00:00')
    by=defaultdict(lambda:[0.,0.,0])
    for t,a,b in values:
        bucket=by[(t-origin).days//size]; bucket[0]+=a; bucket[1]+=b; bucket[2]+=1
    parts=np.array([by[x] for x in sorted(by)])
    point=1-parts[:,0].sum()/parts[:,1].sum()
    rng=np.random.default_rng(seed); samples=[]
    for offset in range(0,draws,5000):
        pick=rng.integers(len(parts),size=(min(5000,draws-offset),len(parts)))
        sums=parts[pick,:2].sum(1)
        samples.append(1-sums[:,0]/sums[:,1])
    tail=.05/(2*family)
    q=np.quantile(np.concatenate(samples),[tail,1-tail])
    return dict(block_days=size,occupied_blocks=len(parts),effective_weight_blocks=parts[:,2].sum()**2/(parts[:,2]**2).sum(),
                resamples=draws,expected_tail_draws=draws*tail,skill=point,lo=q[0],hi=q[1])


def sensitivity(concentration, event):
    out=[]
    for method,reference,lead,label,panel in [('graph_pm','regional_pm',1,'y',concentration),
          *(( 'hazard','regional',h,'onset_window',event) for h in (1,3,6))]:
        val=[]
        for r in panel:
            if int(r['lead'])!=lead:continue
            y=float(r[label]) if label=='y' else r[label]=='True'
            val.append((datetime.fromisoformat(r['issue']),(float(r[method])-y)**2,(float(r[reference])-y)**2))
        for size in (7,14,28):
            out.append(dict(lead=lead,method=method,reference=reference,n=len(val),**block_range(val,size)))
    write_csv(OUT/'V72_DEPENDENCE_SENSITIVITY.csv',out)
    return len(out)


def run():
    tic=perf_counter(); protocol=OUT/'V72_SCOPE.json'
    if digest(protocol)!=protocol.with_suffix('.sha256').read_text().strip():raise ValueError('V72 scope differs')
    source=ROOT/'V3A_EXPERIMENT_REGISTRY.json'; registry=json.loads(source.read_bytes())
    used=[V70/'V70_ONSET_PREDICTIONS.csv.gz',V70/'V70_ARCHITECTURE_PREDICTIONS.csv.gz',V68/'V68_FRESH_PREDICTIONS.csv']
    phases=['v7_0_new_information_and_incident_warning']*2+['v6_8_independent_audit_followup']
    digests={}
    for p,key in zip(used,phases,strict=True):
        rel=p.relative_to(ROOT).as_posix(); found=digest(p)
        if found!=registry[key]['artifacts_sha256'][rel]:raise ValueError(f'Prior result changed for {rel}')
        digests[rel]=found
    event,point,range_=map(rows,used)
    if {r['issue'][:4] for r in event+point}!={'2019'} or {r['issue'][:4] for r in range_}!={'2021'}:
        raise ValueError('Outside development cohort')
    execution=dict(onset_metric_rows=onset(event),interval_metric_rows=intervals(range_),sensitivity_rows=sensitivity(point,event),
                   input_sha256=digests,independent_targets_read=False,fitted_models=0,seconds=perf_counter()-tic)
    write_json(OUT/'V72_DIAGNOSTIC_EXECUTION.json',execution)
    print(json.dumps(execution))


if __name__=='__main__':run()
