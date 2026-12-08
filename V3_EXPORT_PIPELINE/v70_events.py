"""Incident-onset forecasts and true episode-level verification."""

from datetime import UTC, datetime, timedelta
import argparse
import csv
import gzip
import json
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from .contract import utc
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import HOUR
from .v66_events import false_alarm_cutoff
from .v67_short import design, serial
from .v68_benchmark import episode_starts, logistic
from .v69_network import add_context, gzip_csv
from .v70_architecture import LEADS, paired, split, run as concentration_run
from .v70_sources import CAL_END, FIT_END, HALF, STOP, TARGETS, OUT

ARMS=('latest_cal','local','regional','hazard','distribution')
ALERT_CAL=datetime(2018,11,1,tzinfo=UTC)


def onset_steps(path,threshold):
    above=np.asarray(path)>threshold
    return ~above[..., :-2]&above[...,1:-1]&above[...,2:]


def supported(data,obs,threshold,lead):
    checked=[]
    for r in data:
        site=r['site']; i=r['issue']; levels=[obs[site].get(i+k*HOUR) for k in range(lead+2)]
        if None in levels or r['x'][0]>threshold[site]: continue
        sign=onset_steps(levels,threshold[site]); hit=np.flatnonzero(sign)
        checked.append(dict(r,limit=threshold[site],active_at_issue=levels[0]>threshold[site],onset=int(hit[0]+1) if hit.size else 0,
                            onset_window=bool(hit.size),path=levels,latest_rank=r['x'][0]-threshold[site]))
    return checked


def scenario_risk(samples,bank,dynamic,lead):
    forecasts=[]
    for r in samples:
        pred=np.array([dynamic[r['issue'],r['site'],j] for j in range(lead+2)]); vectors=np.maximum(0.,pred+bank[r['site']]);
        odds=onset_steps(vectors,r['limit']).any(1); forecasts.append((ods:=odds.sum()+.5)/(len(odds)+1))
    return np.asarray(forecasts)


def incident_model(fit,library,cal,test,lead,dynamic):
    future=cal+test; n=len(cal); y=np.array([r['onset_window'] for r in fit]); ycal=np.array([r['onset_window'] for r in cal]);
    probabilities={'latest_cal':logistic(np.array([[r['latest_rank']] for r in fit]),y,np.array([[r['latest_rank']] for r in future]))}
    a,b=(np.c_[design(x,TARGETS),[r['x'][:7] for r in x]] for x in (fit,future)); probabilities['local']=logistic(a,y,b)
    a,b=np.c_[a,[r['regional'] for r in fit]],np.c_[b,[r['regional'] for r in future]]
    probabilities['regional']=logistic(a,y,b)
    risk=[]; labels=[]
    for x,r in zip(a,fit,strict=True):
        for h in range(1,(r['onset'] or lead)+1): risk.append(np.r_[x,h/lead,x[-3]*h/lead]); labels.append(r['onset']==h)
    expanded=np.array([np.r_[x,h/lead,x[-3]*h/lead] for x in b for h in range(1,lead+1)])
    instantaneous=logistic(np.array(risk),np.asarray(labels),expanded).reshape((-1,lead)); probabilities['hazard']=1-np.prod(1-instantaneous,axis=1)
    bank={}
    for s in TARGETS:
        q=[r for r in library if r['site']==s]
        if len(q)<64: raise ValueError('Chronological residual scenarios fail specified support')
        picks=np.linspace(0,len(q)-1,64,dtype=int)
        bank[s]=np.array([np.array(q[k]['path'])-np.array([dynamic[q[k]['issue'],s,j] for j in range(lead+2)]) for k in picks])
    probabilities['distribution']=scenario_risk(future,bank,dynamic,lead)
    cuts={m:false_alarm_cutoff(p[:n],ycal) for m,p in probabilities.items()}
    output=[]
    for k,r in enumerate(test,start=n):
        parts={'latest_rank':r['latest_rank']}
        for name,p in probabilities.items():
            parts[name]=float(p[k]); parts[name+'_alert']=cuts[name] is not None and bool(p[k]>=cuts[name])
        output.append(dict(r,**parts))
    return output,cuts


def scores(items,name):
    y=np.array([r['onset_window'] for r in items]); values=np.array([r[name] for r in items]); alerts=np.array([r.get(name+'_alert',False) for r in items]);
    positives=len({r['issue'] for r in items if r['onset_window']})
    return dict(n=len(y),positive_cases=int(y.sum()),positive_issues=positives,
        ap=float(average_precision_score(y,values)) if positives else None,brier=None if name=='latest_rank' else float(np.mean((y-values)**2)),
        recall=None if name=='latest_rank' or not positives else float(alerts[y].mean()),
        fpr=None if name=='latest_rank' else float(alerts[~y].mean()),burden=None if name=='latest_rank' else float(alerts.mean()))


def episodes(items,obs,threshold,lead,method):
    parents={(r['site'],r['issue']):r for r in items}; detected=[]; eligible=[]
    for s in TARGETS:
        for t in episode_starts(obs[s],threshold[s],CAL_END,STOP):
            q=[parents[s,t-d*HOUR] for d in range(1,lead+1) if (s,t-d*HOUR) in parents]
            if not q:continue
            eligible.append(t); alerts=[r['issue'] for r in q if r[method+'_alert']]
            if alerts:detected.append((t-min(alerts))/HOUR)
    cluster=[]
    for t in sorted(eligible):
        if not cluster or t-cluster[-1]>=timedelta(hours=24):cluster.append(t)
    return dict(eligible_station_episodes=len(eligible),regional_24h_separated_episode_count=len(cluster),detected=len(detected),
                recall=len(detected)/len(eligible) if eligible else None,median_warning_h=float(np.median(detected)) if detected else None)


def report(grouped, obs):
    output=[]; boot=[]; alls=[]; eventrows=[]; reliability=[]; removed=0
    for lead,threshold,unfiltered in grouped:
        events=[r for r in unfiltered if r['terminal']+HOUR<=(HALF if r['issue']<HALF else STOP)]
        alls.extend(events); removed+=len(unfiltered)-len(events)
        for group,panel_ in [('all',events),('H1',[r for r in events if r['issue']<HALF]),('H2',[r for r in events if r['issue']>=HALF])]:
            y=np.array([r['onset_window'] for r in panel_])
            for name in ('latest_rank',*ARMS):
                output.append(dict(lead=lead,fold=group,method=name,**scores(panel_,name)))
                if name in ('local','hazard','distribution'):
                    boot.append(dict(lead=lead,fold=group,candidate=name,reference='regional',**paired(panel_,
                        (np.array([r[name] for r in panel_])-y)**2,(np.array([r['regional'] for r in panel_])-y)**2,9)))
                if group=='all' and name in ARMS:
                    for j in range(10):
                        q=[r for r in panel_ if min(9,int(10*r[name]))==j]
                        if q:reliability.append(dict(lead=lead,method=name,bin=j,n=len(q),mean_prob=float(np.mean([r[name] for r in q])),frequency=float(np.mean([r['onset_window'] for r in q]))))
        for name in ARMS: eventrows.append(dict(lead=lead,method=name,**episodes(events,obs,threshold,lead,name)))
    for name,value in [('ONSET_RESULTS',output),('ONSET_UNCERTAINTY',boot),('ONSET_EPISODES',eventrows),('ONSET_RELIABILITY',reliability)]:write_csv(OUT/f'V70_{name}.csv',value)
    gzip_csv(OUT/'V70_ONSET_PREDICTIONS.csv.gz',serial(alls))
    return dict(matched_cases=len(alls),boundary_rows_removed=removed)


def run(context):
    start=perf_counter(); obs,p,past,km,dynamic=context; settings=[]; grouped=[]
    with threadpool_limits(limits=2):
        for lead in LEADS:
            base,_,_=split(p,lead); threshold={s:float(np.quantile([r['y'] for r in base if r['site']==s],.9)) for s in TARGETS}
            a,b,c=split(p,lead,extra=1)
            fit,late,test=[supported(add_context(x,past,km,threshold),obs,threshold,lead) for x in (a,b,c)]
            lib=[r for r in late if r['terminal']+HOUR<ALERT_CAL]; cal=[r for r in late if r['issue']>=ALERT_CAL]
            events,cuts=incident_model(fit,lib,cal,test,lead,dynamic); grouped.append((lead,threshold,events))
            settings.append(dict(lead=lead,thresholds=threshold,cutoffs=cuts,fit=len(fit),residual_library=len(lib),threshold_calibration=len(cal),
                                active_at_issue_despite_latest_below=sum(r['active_at_issue'] for r in events)))
    measured=report(grouped,obs); write_json(OUT/'V70_ONSET_THRESHOLDS.json',settings)
    receipt=dict(seconds=perf_counter()-start,**measured,independent_targets=False,ongoing_target_included=False)
    write_json(OUT/'V70_ONSET_EXECUTION.json',receipt);print(json.dumps(receipt),flush=True)


def report_saved(path):
    from .v70_sources import monitors

    start=perf_counter(); obs,_,_=monitors(); grouped={h:[] for h in LEADS}
    settings=json.loads((OUT/'V70_ONSET_THRESHOLDS.json').read_bytes())
    with gzip.open(path,'rt',encoding='utf-8',newline='') as source:
        for r in csv.DictReader(source):
            for k in ('issue','terminal','cutoff'):r[k]=utc(r[k])
            for k in ('onset_window','active_at_issue',*(m+'_alert' for m in ARMS)):r[k]=r[k]=='True'
            for k in ('latest_rank',*ARMS):r[k]=float(r[k])
            grouped[int(r['lead'])].append(r)
    result=report([(x['lead'],x['thresholds'],grouped[x['lead']]) for x in settings],obs)
    receipt=dict(**result,seconds=perf_counter()-start,refit=False,source=path.name)
    write_json(OUT/'V70_ONSET_BOUNDARY_VERIFICATION.json',receipt); print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    from pathlib import Path

    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--report-saved',type=Path); opts=parser.parse_args()
    if opts.report_saved:report_saved(opts.report_saved)
    else:run(concentration_run())
