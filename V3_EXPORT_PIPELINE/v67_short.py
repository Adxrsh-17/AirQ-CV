"""Causal short-horizon baselines on explicitly bounded historical monitoring data."""

from collections import defaultdict
from datetime import UTC, datetime, timedelta
import json
from math import ceil, sqrt
from time import perf_counter
from urllib.parse import parse_qs, urlsplit

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from .contract import ROOT, digest, utc
from .v6_observation_evidence import OUT as V62, PM, cache_index
from .v6_recovery_sources import CACHE as V64_CACHE
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import HOUR
from .v6_uk_acquire import CACHE as V63_CACHE, config
from .v6_uk_benchmark import read_defra_pm25
from .v65_common import CACHE as V65_CACHE
from .v65_india import qc_station_month, rows
from .v66_events import false_alarm_cutoff

OUT = ROOT/'experiments/AIRQ_ASTRA_V6_7_PREDICTABILITY_20261202'
CACHE = V65_CACHE.parent/'V6-7-Predictability-20261202'
LEADS = (1, 3, 6, 12, 24)
FOLDS = (datetime(2023, 1, 1, tzinfo=UTC), datetime(2023, 7, 1, tzinfo=UTC), datetime(2024, 1, 1, tzinfo=UTC))
METHODS = ('calendar', 'persistence', 'damped', 'ar', 'ar_peer')


def scope(name='SHORT_HORIZON'):
    path = OUT/f'V67_{name}_PROTOCOL.json'
    if digest(path) != path.with_suffix('.sha256').read_text(encoding='ascii').strip():
        raise ValueError('Registered V6.7 protocol identity changed')
    return json.loads(path.read_bytes())


def monitors(region):
    spec = scope()['uk' if region=='UK' else 'india']
    observation, evidence = defaultdict(dict), []
    if region=='UK':
        locations = {s['id']: s for s in config()['sites']}
        index = {r['url']:(p,r) for folder in (V62/'cache', V63_CACHE/'observations', V64_CACHE/'observations')
                 for p,r in cache_index(folder).values()}
        for site in spec['stations']:
            for year in spec['years']:
                url = f'https://uk-air.defra.gov.uk/datastore/data_files/site_data/{site}_{year}.csv?v=1'
                path, receipt = index[url]
                if digest(path)!=receipt['sha256']:
                    raise ValueError('AURN archive body changed')
                start, stop = (datetime(y,1,1,tzinfo=UTC) for y in (year,year+1))
                expected = {start+k*HOUR for k in range(1, int((stop-start)/HOUR)+1)}
                (hours,meta,details), _, clock = read_defra_pm25(path.read_bytes(),locations[site],expected)
                valid = {stamp: values[PM] for stamp,values in hours.items() if PM in values}
                observation[site].update(valid)
                evidence.append(dict(region=region,site=site,year=year,month='all',eligible_hours=len(valid),sha256=receipt['sha256'],clock=clock))
    else:
        for path,receipt in cache_index(V65_CACHE/'xkdr').values():
            if '/v1/measurements?' not in receipt['url']:
                continue
            query = parse_qs(urlsplit(receipt['url']).query)
            site, = query['station']
            year, month = map(int,query['start'][0][:7].split('-'))
            if site != spec['station'] or year not in spec['years'] or month not in spec['months']:
                continue
            if digest(path)!=receipt['sha256']:
                raise ValueError('XKDR archive body changed')
            valid, _, _ = qc_station_month(rows(path.read_bytes()),site)
            observation[site].update(valid)
            evidence.append(dict(region=region,site=site,year=year,month=month,eligible_hours=len(valid),sha256=receipt['sha256'],clock='validated hour-end UTC half-hour'))
    return dict(observation), evidence


def schedule(region):
    period = scope()
    for year in (2022,2023):
        first, last = (datetime(y,1,1,tzinfo=UTC) for y in (year, year+1))
        for hours in range(0,int((last-first)/HOUR),3):
            issue = first+hours*HOUR
            if region=='UK' or issue.month in period['india']['months']:
                yield issue if region=='UK' else issue+HOUR/2


def history(obs, cutoff):
    x = np.array([obs.get(cutoff-j*HOUR,np.nan) for j in range(24)])
    mask = np.isfinite(x)
    recent = np.flatnonzero(mask[:4])
    if not recent.size or mask[:6].sum()<4 or mask.sum()<18:
        return None
    v = x[recent[0]]
    m3 = np.nanmean(x[:3]) if mask[:3].any() else v
    m6, m24 = np.nanmean(x[:6]), np.nanmean(x)
    return (float(v),float(m3),float(m6),float(m24),float(v-m6),float(m6-m24),float(recent[0]))


def panel(observation, dates, delay):
    result=[]
    for issue in dates:
        cutoff=issue-delay*HOUR
        past={site:f for site,obs in observation.items() if (f:=history(obs,cutoff)) is not None}
        for site,x in past.items():
            peers=[f[0] for s,f in past.items() if s!=site]
            peer=(sum(peers)/len(peers)-x[0]) if peers else 0.
            for lead in LEADS:
                terminal=issue+lead*HOUR
                target=observation[site].get(terminal)
                if target is not None and np.isfinite(target):
                    result.append(dict(issue=issue,terminal=terminal,cutoff=cutoff,site=site,lead=lead,y=target,
                                       x=(*x,peer,len(peers))))
    return result


def row_key(r):
    return r['issue'],r['site'],r['lead']


def chronological(rows_,begin,end,lead):
    return ([r for r in rows_ if r['lead']==lead and r['terminal'] <= begin],
            [r for r in rows_ if r['lead']==lead and begin <= r['issue'] < end and r['terminal'] <= end])


def design(rows_,sites):
    result=[]
    for r in rows_:
        t=r['terminal']
        day=2*np.pi*(t.timetuple().tm_yday-1)/365.25
        hour=2*np.pi*(t.hour+t.minute/60)/24
        result.append([*(float(r['site']==site) for site in sites),np.sin(day),np.cos(day),np.sin(hour),np.cos(hour),np.sin(2*hour),np.cos(2*hour)])
    return np.array(result)


def scale(fit, evaluate, alpha=15):
    centre=fit.mean(0); spread=fit.std(0); spread[spread<1e-9]=1
    return (fit-centre)/spread,(evaluate-centre)/spread


def forecast(fit,test,sites,extra=None):
    a,b=design(fit,sites),design(test,sites)
    x,v=(np.array([r['x'] for r in data]) for data in (fit,test))
    y=np.array([r['y'] for r in fit]); weights=np.linalg.lstsq(a,y,rcond=None)[0]
    d=x[:,0]-a@weights; base=a@weights
    beta=np.clip(d@(y-base)/np.dot(d,d),0,1) if d.any() else 0.
    result=dict(calendar=b@weights,persistence=v[:,0],damped=b@weights+beta*(v[:,0]-b@weights))
    for name,cols in (('ar',7),('ar_peer',9)):
        p,q=scale(np.c_[a,x[:,:cols]],np.c_[b,v[:,:cols]])
        result[name]=Ridge(alpha=15).fit(p,y).predict(q)
    if extra:
        p,q=scale(np.c_[a,x[:,:7],np.asarray([r[extra] for r in fit])],np.c_[b,v[:,:7],np.asarray([r[extra] for r in test])])
        result[extra]=Ridge(alpha=15).fit(p,y).predict(q)
    return {name:np.maximum(value,0) for name,value in result.items()}


def score(items, method, reference='ar'):
    y=np.array([r['y'] for r in items]); p=np.array([r[method] for r in items]); d=p-y
    base=np.array([r['calendar'] for r in items]); mse=np.mean(d*d)
    norm=np.mean([(r[reference]-r['y'])**2 for r in items])
    return dict(n=len(y),origins=len({r['issue'] for r in items}),rmse=sqrt(mse),mae=float(np.abs(d).mean()),bias=float(d.mean()),
                r2=float(1-mse/y.var()) if y.var() else None,anomaly_r2=float(1-mse/(y-base).var()) if (y-base).var() else None,
                mse_skill=float(1-mse/norm) if norm else None,reference=reference)


def paired(items,candidate,reference,actual='y'):
    groups=defaultdict(lambda:defaultdict(lambda:np.zeros(2)))
    for r in items:
        t=r['issue']; key=(t.year,t.month)
        groups[key][(t.day-1)//7]+=[(r[name]-r[actual])**2 for name in (candidate,reference)]
    rng=np.random.default_rng(6707); sim=np.zeros((2000,2)); totals=np.zeros(2); blocks=0
    for key in sorted(groups):
        group=np.array(list(groups[key].values())); blocks+=len(group)
        totals+=group.sum(0); sim+=group[rng.integers(len(group),size=(2000,len(group)))].sum(1)
    if not totals[1] or np.any(sim[:,1]==0):
        return dict(skill=None,lower95=None,upper95=None,lower99=None,upper99=None,blocks=blocks)
    quantiles=np.quantile(1-sim[:,0]/sim[:,1],[.025,.975,.005,.995])
    return dict(skill=float(1-totals[0]/totals[1]),**dict(zip(('lower95','upper95','lower99','upper99'),map(float,quantiles),strict=True)),blocks=blocks)


def merge(rows_,estimates,**metadata):
    return [dict(r,**metadata,**{name:float(value[i]) for name,value in estimates.items()}) for i,r in enumerate(rows_)]


def warning(fit,test,sites):
    issues=sorted({r['issue'] for r in fit}); cutoff=issues[int(.75*len(issues))]
    train=[r for r in fit if r['terminal']<=cutoff]
    calibration=[r for r in fit if r['issue']>=cutoff]
    thresholds={s:float(np.quantile([r['y'] for r in train if r['site']==s],.9)) for s in sites}
    events=lambda data: np.array([r['y']>thresholds[r['site']] for r in data],dtype=int)
    y, yc, yt=(events(data) for data in (train,calibration,test))
    d=design(train,sites); future=design(calibration+test,sites)
    p,q=scale(d,future)
    calendar=LogisticRegression(C=.1,max_iter=200).fit(p,y).predict_proba(q)[:,1]
    p,q=scale(np.c_[d,[r['x'][:7] for r in train]],np.c_[future,[r['x'][:7] for r in calibration+test]])
    prob=LogisticRegression(C=.1,max_iter=200).fit(p,y).predict_proba(q)[:,1]
    pred=forecast(train,calibration+test,sites)['ar']
    n=len(calibration); residual=np.array([r['y'] for r in calibration])-pred[:n]
    lo,hi=np.quantile(residual,[.1,.9]); residual.sort()
    rstep=np.array([thresholds[r['site']] for r in calibration+test])-pred
    cdf=(n-np.searchsorted(residual,rstep,side='right')+.5)/(n+1)
    estimates=dict(calendar_event=calendar,history_event=prob,residual_event=cdf)
    out=[]
    for i,r in enumerate(test):
        out.append(dict(r,actual=int(yt[i]),threshold=thresholds[r['site']],low=max(0.,pred[n+i]+lo),high=max(0.,pred[n+i]+hi),center=pred[n+i]))
    for name,value in estimates.items():
        alert=false_alarm_cutoff(value[:n],yc.astype(bool))
        for r,predicted in zip(out,value[n:],strict=True):
            r[name]=float(predicted); r[name+'_alert']=bool(predicted>=alert)
    return out


def event_score(items,method):
    y=np.array([r['actual'] for r in items],dtype=bool); p=np.array([r[method] for r in items]); alert=np.array([r[method+'_alert'] for r in items]);
    true=np.array([r['y'] for r in items]); lower=np.array([r['low'] for r in items]); upper=np.array([r['high'] for r in items]); center=np.array([r['center'] for r in items]);
    return dict(n=len(y),events=int(y.sum()),positive_origins=len({r['issue'] for r in items if r['actual']}),
                ap=float(average_precision_score(y,p)) if y.any() else None,brier=float(((p-y)**2).mean()),
                recall=float(alert[y].mean()) if y.any() else None,fpr=float(alert[~y].mean()) if (~y).any() else None,
                central80_coverage=float(((true>=lower)&(true<=upper)).mean()),width=float((upper-lower).mean()),
                peak_bias=float((center[y]-true[y]).mean()) if y.any() else None)


def serial(items):
    return [{k:(v.isoformat() if isinstance(v,datetime) else v) for k,v in r.items() if k!='x'} for r in items]


def run():
    start=perf_counter(); spec=scope(); all_metrics=[]; all_intervals=[]; offers=[]; event_metrics=[]; event_intervals=[]; reliability=[]; seasons=[]; receipts=[]
    for region in ('UK','India'):
        obs,evidence=monitors(region); receipts.extend(evidence); sites=sorted(obs)
        dates=list(schedule(region)); arms={lag:panel(obs,dates,lag) for lag in spec['sensitivities_delay_h']}
        saved=[]; events=[]
        with threadpool_limits(limits=2):
            for idx,(begin,end) in enumerate(zip(FOLDS[:-1],FOLDS[1:],strict=True),1):
                for lead in LEADS:
                    splits={lag:chronological(data,begin,end,lead) for lag,data in arms.items()}
                    common=set.intersection(*(set(map(row_key,part[1])) for part in splits.values()))
                    fit,test=splits[1]
                    if len({r['issue'] for r in fit})<150 or len({r['issue'] for r in test})<150:
                        raise ValueError('Insufficient chronological support')
                    saved.extend(merge(test,forecast(fit,test,sites),fold=idx))
                    events.extend(dict(r,fold=idx) for r in warning(fit,test,sites))
                    matched={}
                    for lag,(f,t) in splits.items():
                        keep=[r for r in t if row_key(r) in common]
                        matched[lag]=merge(keep,forecast(f,keep,sites))
                        offers.append(dict(region=region,fold=idx,lead=lead,delay_h=lag,eligible=len(t),matched=len(keep),**{k:v for k,v in score(matched[lag],'ar').items() if k!='reference'}))
                    for lag in (3,6):
                        compare=[dict(r,delay1=ref['ar']) for r,ref in zip(matched[lag],matched[1],strict=True) if row_key(r)==row_key(ref)]
                        if len(compare)!=len(common): raise ValueError('Delay panel key order changed')
                        all_intervals.append(dict(region=region,fold=idx,lead=lead,candidate=f'ar_delay{lag}',reference='ar_delay1',**paired(compare,'ar','delay1')))
        for fold in ('all',1,2):
            for lead in LEADS:
                samples=[r for r in saved if r['lead']==lead and fold in ('all',r['fold'])]
                warnings=[r for r in events if r['lead']==lead and fold in ('all',r['fold'])]
                for method in METHODS:
                    all_metrics.append(dict(region=region,fold=fold,lead=lead,method=method,**score(samples,method,'damped')))
                for m,ref in (('ar','damped'),('ar_peer','ar'),('ar','persistence')):
                    all_intervals.append(dict(region=region,fold=fold,lead=lead,candidate=m,reference=ref,**paired(samples,m,ref)))
                for m in ('calendar_event','history_event','residual_event'):
                    event_metrics.append(dict(region=region,fold=fold,lead=lead,method=m,**event_score(warnings,m)))
                    if fold=='all':
                        for b in range(10):
                            data=[r for r in warnings if min(9,int(10*r[m]))==b]
                            if data:
                                reliability.append(dict(region=region,lead=lead,method=m,bin=b,n=len(data),p=float(np.mean([r[m] for r in data])),frequency=float(np.mean([r['actual'] for r in data]))))
                for m,ref in (('history_event','calendar_event'),('residual_event','history_event')):
                    event_intervals.append(dict(region=region,fold=fold,lead=lead,candidate=m,reference=ref,**paired(warnings,m,ref,'actual')))
                if fold=='all':
                    for months in ((12,1,2),(3,4,5),(6,7,8),(9,10,11)):
                        group=[r for r in samples if r['issue'].month in months]
                        if group:
                            seasons.append(dict(region=region,lead=lead,months='-'.join(map(str,months)),**score(group,'ar','damped')))
        base=OUT if region=='UK' else CACHE
        base.mkdir(parents=True,exist_ok=True)
        write_csv(base/f'{region.upper()}_SHORT_PREDICTIONS.csv',serial(saved)); write_csv(base/f'{region.upper()}_SHORT_EVENTS.csv',serial(events))
    for name,value in [('V67_SHORT_HORIZON_RESULTS',all_metrics),('V67_SHORT_UNCERTAINTY',all_intervals),('V67_SHORT_DELAY',offers),
                       ('V67_EVENT_RESULTS',event_metrics),('V67_EVENT_UNCERTAINTY',event_intervals),('V67_EVENT_RELIABILITY',reliability),
                       ('V67_SEASONAL_ERRORS',seasons),('V67_MONITOR_RECEIPTS',receipts)]:
        write_csv(OUT/f'{name}.csv',value)
    report=dict(wall_seconds=perf_counter()-start,point_rows=len(all_metrics),event_rows=len(event_metrics),new_monitor_bytes=0,independent_reads=False)
    write_json(OUT/'V67_SHORT_EXECUTION.json',report); print(json.dumps(report),flush=True)


if __name__=='__main__':
    run()
