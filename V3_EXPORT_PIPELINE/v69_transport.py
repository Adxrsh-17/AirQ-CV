"""Matched weekly issued-wind comparisons and isolated privileged diagnostics."""

from collections import defaultdict
from datetime import timedelta
import csv
import gzip
import json
from math import cos, hypot, radians, ceil
from statistics import NormalDist
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .contract import digest, utc
from .v6_observation_evidence import cache_index
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import HOUR
from .v67_short import merge, panel, score, serial
from .v67_sources import isd_parse
from .v68_benchmark import FIT_END, CAL_END, STOP, HALF, ordered
from .v68_transport import offset, vector
from .v69_network import LEADS, add_context, extra_point, gzip_csv, histories
from .v69_sources import CACHE, OUT, monitor, scope, sites


def archived_predictions():
    with gzip.open(OUT/'V69_REGIONAL_PREDICTIONS.csv.gz','rt',newline='',encoding='utf-8') as f:
        for r in csv.DictReader(f):
            yield {**r,**{k:float(r[k]) for k in ('y','calendar','persistence','damped','ar','ar_peer','regional_pm','distance_pm','nearest_pm')},
                   **{k:utc(r[k]) for k in ('issue','terminal','cutoff')},'lead':int(r['lead'])}


def transport_peer(row,wind,obs,geometry,rule):
    receptor=row['site']; speed=hypot(*wind); terms=[]
    for sid,data in obs.items():
        if sid==receptor: continue
        delta=offset(geometry[receptor],geometry[sid]); distance=hypot(*delta)
        factor=1.; when=row['cutoff']
        if rule!='latest_distance':
            if speed<.5: continue
            delay=distance/(3.6*speed)
            if delay>18: continue
            when=(row['terminal']-timedelta(hours=delay)).replace(minute=0,second=0,microsecond=0)
            if when>row['cutoff']: continue
            if rule!='same_age':
                factor=float(delta@wind)/(distance*speed)*(1 if rule=='reverse' else -1)
                if factor<cos(radians(45)): continue
        if when in data:
            terms.append((factor/distance,data[when],(row['cutoff']-when)/HOUR))
    total=sum(x[0] for x in terms)
    return (sum(w*v for w,v,_ in terms)/total,len(terms),sum(w*a for w,_,a in terms)/total) if total else (None,0,None)


def weekly(sample,method,reference):
    by_week=defaultdict(lambda:np.zeros(2))
    for r in sample:
        t=r['issue']; iso=t.isocalendar(); key=((t.month%12)//3,iso.year,iso.week)
        by_week[key]+=[(r[k]-r['y'])**2 for k in (method,reference)]
    arr=np.array(list(by_week.values())); totals=arr.sum(0); mean=arr.mean(0)
    if totals[1]==0: return dict(skill=None,lower=None,upper=None,blocks=len(arr),projected_weeks_at_5pct=None)
    skill=1-totals[0]/totals[1]; sd=float(np.std((arr[:,0]-(1-skill)*arr[:,1])/mean[1],ddof=1)) if len(arr)>1 else 0.
    minimum=ceil(((NormalDist().inv_cdf(1-.05/6)+NormalDist().inv_cdf(.8))*sd/.05)**2)
    draws=np.zeros((3000,2)); rng=np.random.default_rng(6907)
    for s in sorted({k[0] for k in by_week}):
        values=np.array([v for k,v in by_week.items() if k[0]==s]); draws+=values[rng.integers(len(values),size=(len(draws),len(values)))].sum(1)
    bounds=[float(x) for x in np.quantile(1-draws[:,0]/draws[:,1],[.05/6,1-.05/6])] if len(arr)>=20 and np.all(draws[:,1]>0) else [None,None]
    return dict(skill=float(skill),lower=bounds[0],upper=bounds[1],blocks=len(arr),projected_weeks_at_5pct=minimum)


def observed_wind():
    record=json.loads((OUT/'V69_OBSERVED_WIND_MANIFEST.json').read_bytes())
    if record['status']!='VERIFIED': return {}
    path,_=cache_index(CACHE/'observed_weather')[record['sha256']]
    if digest(path)!=record['sha256']: raise ValueError('Observed diagnostic changed')
    return isd_parse(path.read_bytes(),record['station'],2021)[0]


def diagnostics(obs,geometry,active,issued):
    all_hours=sorted({r['issue'] for r in issued}); old=[t for t in sorted({t for sid in active for t in obs[sid]}) if t<FIT_END]
    ids=sorted(set(old)|set(all_hours)); past,km=histories(obs,ids,geometry)
    p=[r for r in panel(obs,ids,1) if r['site'] in active and r['lead'] in LEADS]; summaries=[]; saved=[]; observed=observed_wind()
    for lead in LEADS:
        fit,_,test=ordered(p,lead)
        fut=[]
        for r in fit+test:
            contemporaneous=[o[r['terminal']] for s,o in obs.items() if r['site']!=s and r['terminal'] in o]
            if contemporaneous: fut.append(dict(r,future=(float(np.mean(contemporaneous)),len(contemporaneous),*r['x'][7:])))
        train,_,validation=ordered(fut,lead)
        if not validation or not train: continue
        estimates=extra_point(train,validation,active,('future',)); saved.extend(dict(r,panel='nondeployable_future_peer') for r in estimates)
        summaries.append(dict(lead=lead,diagnostic='nondeployable_future_peer',n=len(estimates),**weekly(estimates,'future_pm','ar_peer')))
        # Comparison on exact overlap with issued forecast cases. No weather is used in the forecast benchmark.
        w=[]
        for r in issued:
            if r['lead']!=lead or r['terminal'] not in observed: continue
            vec=np.array(observed[r['terminal']][:2]); val,_,_=transport_peer(r,vec,obs,geometry,'directed')
            point=r['ar_peer'] if val is None else max(0.,r['ar_peer']+.2*(val-r['persistence']))
            w.append(dict(r,observed_wind_pm=point,observed_edge=val is not None))
        if w:
            summaries.append(dict(lead=lead,diagnostic='nondeployable_target_hour_airport_wind',n=len(w),**weekly(w,'observed_wind_pm','ar_peer')))
    if saved: gzip_csv(OUT/'V69_PRIVILEGED_FUTURE_PEER.csv.gz',serial(saved))
    return summaries


def run():
    start=perf_counter(); spec=scope(); obs,_,_=monitor(); geometry={s['id']:s for s in sites()}
    active=sorted(r['id'] for r in spec['roster']); wind=json.loads((OUT/'V69_WIND_MANIFEST.json').read_bytes());
    verified={utc(r['issue']):r['nodes'] for r in wind['receipts'] if r['status']=='VERIFIED'}
    predicted=[]
    for r in archived_predictions():
        if r['issue'] not in verified: continue
        vec=vector(verified[r['issue']],r['site'],r['lead']); r['wind_u_ms'],r['wind_v_ms']=map(float,vec)
        for arm in ('directed','reverse','same_age','latest_distance'):
            peer,n,age=transport_peer(r,vec,obs,geometry,arm); r[f'{arm}_age']=age; r[f'{arm}_edges']=n
            r[arm]=r['ar_peer'] if peer is None else max(0.,r['ar_peer']+.2*(peer-r['persistence']))
        predicted.append(r)
    point=[]; uncertainties=[]
    for lead in LEADS:
        value=[r for r in predicted if r['lead']==lead]
        if not value: continue
        for arm in ('ar','damped','ar_peer','regional_pm','distance_pm','directed','reverse','same_age','latest_distance'):
            point.append(dict(lead=lead,method=arm,directed_support=sum(r['directed_edges']>0 for r in value),
                active_edges_rows=sum(r.get(arm+'_edges',0)>0 for r in value),**score(value,arm,'ar_peer')))
            if arm=='directed':
                for ref in ('ar_peer','distance_pm','same_age','reverse','latest_distance','ar','damped'):
                    uncertainties.append(dict(lead=lead,method=arm,reference=ref,**weekly(value,arm,ref)))
    if point:
        write_csv(OUT/'V69_TRANSPORT_PREDICTABILITY_RESULTS.csv',point)
        write_csv(OUT/'V69_TRANSPORT_UNCERTAINTY.csv',[r for r in uncertainties if r['reference'] not in ('ar','damped')])
        write_csv(OUT/'V69_TRANSPORT_LOCAL_CONTROLS.csv',[dict(lead=r['lead'],candidate=r['method'],**{k:v for k,v in r.items() if k not in ('lead','method')})
                                                         for r in uncertainties if r['reference'] in ('ar','damped')])
        gzip_csv(OUT/'V69_TRANSPORT_PREDICTIONS.csv.gz',serial(predicted))
        with threadpool_limits(limits=2): noncausal=diagnostics(obs,geometry,active,predicted)
        if noncausal: write_csv(OUT/'V69_PRIVILEGED_DIAGNOSTICS.csv',noncausal)
    else:
        write_csv(OUT/'V69_TRANSPORT_PREDICTABILITY_RESULTS.csv',[dict(status='NO_MATCHED_ISSUED_WIND',n=0)])
    result=dict(verified_issue_dates=len(verified),matched_rows=len(predicted),seconds=perf_counter()-start,independent_targets=False)
    write_json(OUT/'V69_TRANSPORT_EXECUTION.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__': run()
