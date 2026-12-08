"""Chronological UK information-value test at assumed monitor latency."""

import argparse
from collections import defaultdict
from datetime import UTC, datetime, timedelta
import json
import math
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score

from .contract import digest, utc
from .v6_observation_evidence import OUT as V62, PM, cache_index
from .v6_recovery_sources import CACHE as V64_CACHE, OUT as V64
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import HOUR
from .v6_uk_acquire import CACHE as V63_CACHE, OUT as V63, config, daily_gefs
from .v6_uk_benchmark import SEASONS, design, fit, paired_uncertainty, read_defra_pm25, records
from .v65_common import OUT, PROTOCOL, scope


def history_bins(observations, issue, lag):
    end=issue-lag*HOUR
    spans=[(0,24),(24,24),(48,24),(0,6)]
    features=[]
    for offset,count in spans:
        vals=[observations[t] for j in range(count) if (t:=end-(j+offset)*HOUR) in observations]
        if len(vals)<(18 if count==24 else 4):
            return None
        features.append(float(np.mean(vals)))
    return features


def load_aurn(sites, issues):
    inputs={r['url']:(p,r) for origin in (V62/'cache',V63_CACHE/'observations',V64_CACHE/'observations')
            for p,r in cache_index(origin).values()}
    calendar=defaultdict(set)
    for issue in issues:
        for h in range(-75,73):
            t=issue+h*HOUR
            calendar[t.year].add(t)
    data=defaultdict(dict)
    for station in sites:
        for year in sorted(calendar.keys() & {2022,2023,2024,2025}):
            url=f"https://uk-air.defra.gov.uk/datastore/data_files/site_data/{station['id']}_{year}.csv?v=1"
            p,r=inputs[url]
            if digest(p)!=r['sha256']:
                raise ValueError('AURN cache hash changed')
            (hours,_,_),_,_=read_defra_pm25(p.read_bytes(),station,calendar[year])
            for t,v in hours.items():
                if PM in v:
                    if t in data[station['id']] and data[station['id']][t]!=v[PM]:
                        raise ValueError('Conflicting annual boundary hour')
                    data[station['id']][t]=v[PM]
    return data


def panel(data, issues, raw, lag):
    result=[]
    for issue in sorted(set(issues)):
        for site, obs in data.items():
            history=history_bins(obs,issue,lag)
            if history is None:
                continue
            for lead in (24,48,72):
                stop=issue+lead*HOUR
                vals=[obs[t] for j in range(24) if (t:=stop-j*HOUR) in obs]
                if len(vals)>=18:
                    row=dict(issue_utc=issue.isoformat(),year=issue.year,month=issue.month,
                        season=SEASONS[issue.month-1],site=site,lead=lead,pm25=float(np.mean(vals)),
                        target_end_utc=stop.isoformat(),history_latest_allowed_utc=(issue-lag*HOUR).isoformat(),
                        history=history)
                    if (issue,site,lead) in raw:
                        row['raw_gefs']=raw[issue,site,lead]
                    result.append(row)
    return result


def residual_ridge(a,b,y,hx,vx):
    location=np.linalg.lstsq(a,hx,rcond=None)[0]
    f,g=hx-a@location,vx-b@location
    scales=np.std(f,axis=0)
    scales=np.where(scales>0,scales,1.)
    return Ridge(alpha=10,fit_intercept=False).fit(f/scales,y).predict(g/scales)


def fit_and_predict(train, val, sites, use_chem):
    a,b=design(train,sites),design(val,sites)
    y=np.array([r['pm25'] for r in train]); test_y=np.array([r['pm25'] for r in val])
    base=np.linalg.lstsq(a,y,rcond=None)[0]
    res=y-a@base
    hx,vx=[np.asarray([r['history'] for r in part]) for part in (train,val)]
    train_anom=hx[:,0]-a@base
    denom=float(train_anom@train_anom)
    beta=float(np.clip(train_anom@res/denom,0,1)) if denom else 0.
    centre=b@base
    forecasts={'climatology':centre,'persistence':vx[:,0],
               'damped_persistence':centre+beta*(vx[:,0]-centre),
               'ar_history':centre+residual_ridge(a,b,res,hx,vx)}
    event_features={'calendar_event':(a,b),'history_event':(np.c_[a,hx],np.c_[b,vx])}
    if use_chem:
        obs_coef,gefs_coef,slope=fit(train,sites)
        tr=np.array([r['raw_gefs'] for r in train]); vr=np.array([r['raw_gefs'] for r in val])
        forecasts.update(raw_gefs=vr,chemistry_only=b@obs_coef+slope*(vr-b@gefs_coef),
            chemistry_history=centre+residual_ridge(a,b,res,np.c_[hx,tr],np.c_[vx,vr]))
        event_features.update(chemistry_event=(np.c_[a,tr],np.c_[b,vr]),joint_event=(np.c_[a,hx,tr],np.c_[b,vx,vr]))
    levels={site:float(np.quantile([r['pm25'] for r in train if r['site']==site],.9)) for site in sites}
    train_event=np.array([v>=levels[r['site']] for v,r in zip(y,train,strict=True)])
    test_event=np.array([v>=levels[r['site']] for v,r in zip(test_y,val,strict=True)])
    probabilities={}
    for key,(x,v) in event_features.items():
        mean=x.mean(axis=0); norm=x.std(axis=0); norm=np.where(norm>0,norm,1.)
        probabilities[key]=LogisticRegression(C=1,max_iter=500).fit((x-mean)/norm,train_event).predict_proba((v-mean)/norm)[:,1]
    output=[]
    for i,r in enumerate(val):
        row=dict(r,threshold_90=levels[r['site']],actual_event=int(test_event[i]))
        row.update({k:max(0.,float(v[i])) for k,v in forecasts.items()})
        row.update({k:float(v[i]) for k,v in probabilities.items()})
        output.append(row)
    return output


def evaluate(results,methods):
    truth=np.asarray([r['pm25'] for r in results]); ref=np.asarray([r['climatology'] for r in results])
    ref_mse=np.mean((ref-truth)**2); anomalies=truth-ref
    event=np.asarray([r['actual_event'] for r in results],dtype=bool)
    levels=np.asarray([r['threshold_90'] for r in results])
    metrics=[]
    for key in methods:
        p=np.asarray([r[key] for r in results]); mse=float(np.mean((p-truth)**2))
        metrics.append(dict(method=key,n=len(p),origins=len({r['issue_utc'] for r in results}),
            MAE=float(np.mean(abs(p-truth))),RMSE=math.sqrt(mse),bias=float(np.mean(p-truth)),
            R2=1-mse/float(truth.var()),anomaly_R2=1-mse/float(anomalies.var()),skill=1-mse/float(ref_mse),
            pred_sd=float(p.std()),pred_p99=float(np.quantile(p,.99)),observed_p99=float(np.quantile(truth,.99)),
            event_count=int(event.sum()),event_hits=int(((p>=levels)&event).sum()),false_alarms=int(((p>=levels)&~event).sum())))
    event_metrics=[]
    reference=np.asarray([r['calendar_event'] for r in results]); brier0=float(np.mean((reference-event)**2))
    for k in (k for k in ('calendar_event','history_event','chemistry_event','joint_event') if k in results[0]):
        p=np.asarray([r[k] for r in results]); bs=float(np.mean((p-event)**2)); hit=(p>=.5)&event
        event_metrics.append(dict(model=k,n=len(p),events=int(event.sum()),brier=bs,brier_skill=1-bs/brier0,
            average_precision=float(average_precision_score(event,p)) if event.any() else None,
            hits_at_p5=int(hit.sum()),false_alarms_at_p5=int(((p>=.5)&~event).sum())))
    return metrics,event_metrics


def run(mode):
    started=perf_counter()
    spec=scope()['uk']; use=mode=='chemistry'; sites=config()['sites']; site_ids=[s['id'] for s in sites]
    days=spec['chemistry_days_in_each_month'] if use else spec['dense_days_in_each_month']
    years=[2024,2025] if use else spec['years']
    dates=[datetime(y,m,d,tzinfo=UTC) for y in years for m in range(1,13) for d in days]
    raw={}; train_chem_dates=set()
    if use:
        prior=[*records(V63/'AIRQ_ASTRA_V6_3_UK_DATASET_MANIFEST.csv'),*records(V64/'UK_2022_TRAINING_MANIFEST.csv')]
        for r in prior:
            if r['paired']=='1' and int(r['year'])<=2024:
                t=utc(r['issue_utc']); train_chem_dates.add(t); raw[t,r['site'],int(r['lead'])]=float(r['raw_gefs'])
        live=json.loads((OUT/'UK_CHEMISTRY_RECEIPTS.json').read_bytes())
        for receipt in live:
            issue=utc(receipt['issue_utc'])
            if issue not in dates:
                raise ValueError('Unregistered chemistry evaluation date')
            if 'error' in receipt:
                continue
            if receipt['protocol_sha256']!=digest(PROTOCOL):
                raise ValueError('Chemistry checkpoint scope changed')
            for site in site_ids:
                for h in spec['lead_hours']:
                    raw[issue,site,h]=daily_gefs([receipt['values'][str(k)][site] for k in range(h-18,h+7,6)])
    observations=load_aurn(sites,set(dates)|train_chem_dates)
    data=panel(observations,set(dates)|train_chem_dates,raw,spec['history_lag_hours'])
    if use:
        data=[r for r in data if 'raw_gefs' in r]
    out=[]; support=[]
    for year in (2024,2025):
        following=[r for r in data if r['year']==year and utc(r['issue_utc']) in dates]
        training=[r for r in data if r['year'] in spec['fit_years_by_validation_year'][str(year)] and
                  (not use or utc(r['issue_utc']) in train_chem_dates)]
        if any(utc(r['target_end_utc']).year>=year for r in training):
            raise ValueError('Training target leakage')
        origins=len({r['issue_utc'] for r in following}); months=len({r['month'] for r in following})
        support.append(dict(year=year,origins=origins,months=months,training_rows=len(training),validation_rows=len(following)))
        if origins<(18 if use else 144) or months<(10 if use else 12):
            write_json(OUT/f'UK_{mode.upper()}_EXECUTION.json',dict(status='SUPPORT_GATE_FAILED',support=support))
            return
        for lead in spec['lead_hours']:
            out.extend(fit_and_predict([r for r in training if r['lead']==lead],[r for r in following if r['lead']==lead],site_ids,use))
    methods=spec['chemical_models' if use else 'dense_models']
    candidate, reference=('chemistry_history','chemistry_only') if use else ('ar_history','climatology')
    metrics,events,intervals=[],[],[]
    for year in ('all',2024,2025):
        for lead in ('all',24,48,72):
            part=[r for r in out if year in ('all',r['year']) and lead in ('all',r['lead'])]
            a,b=evaluate(part,methods)
            metrics.extend(dict(year=year,lead=lead,**m) for m in a)
            events.extend(dict(year=year,lead=lead,**m) for m in b)
            intervals.append(dict(year=year,lead=lead,**paired_uncertainty(part,candidate,reference)))
    tag='UK_'+mode.upper()+'_'
    for suffix, table in [('METRICS',metrics),('EVENTS',events),('UNCERTAINTY',intervals),('PREDICTIONS',out)]:
        write_csv(OUT/f'{tag}{suffix}.csv',table)
    result=dict(status='COMPLETED_ASSUMED_MONITOR_LATENCY',history_lag_h=spec['history_lag_hours'],evaluation_rows=len(out),
                support=support,primary=intervals[0],wall_seconds=perf_counter()-started)
    write_json(OUT/f'{tag}EXECUTION.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('panel',choices=('dense','chemistry'))
    run(ap.parse_args().panel)
