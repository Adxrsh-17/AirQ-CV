"""Fixed matched regional histories and event forecasts for new South Coast sites."""

from collections import defaultdict
from datetime import UTC, datetime
import gzip
import csv
import io
import json
from math import hypot, sqrt
from time import perf_counter

import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from .contract import utc
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import HOUR
from .v66_events import false_alarm_cutoff
from .v67_short import design, forecast, history, merge, panel, scale, score, serial
from .v68_benchmark import CAL_END, FIT_END, HALF, STOP, episode_scores, event_arrays, event_metrics, event_predictions, logistic, ordered, rolling_target
from .v68_transport import offset
from .v69_sources import monitor, OUT, scope, sites

LEADS=(1,3,6)


def blocked(data,loss,reference,events=False):
    groups=defaultdict(lambda:defaultdict(lambda:np.zeros(3)))
    for r,a,b in zip(data,loss,reference,strict=True):
        t=r['issue']; groups[t.month][(t.day-1)//7]+=[a,b,1]
    boot=np.zeros((2000,3)); rng=np.random.default_rng(6907); sizes=[]; total=np.zeros(3)
    for month in sorted(groups):
        a=np.array([groups[month][k] for k in sorted(groups[month])]); total+=a.sum(0); sizes.extend(a[:,2]);
        boot+=a[rng.integers(len(a),size=(len(boot),len(a)))].sum(1)
    if total[1]==0: raise ValueError('Reference loss denominator is zero')
    lo,hi=np.quantile(1-boot[:,0]/boot[:,1],[.05/6,1-.05/6]) if np.all(boot[:,1]>0) else (np.nan,np.nan)
    return dict(skill=float(1-total[0]/total[1]),lower=float(lo) if np.isfinite(lo) else None,
                upper=float(hi) if np.isfinite(hi) else None,blocks=len(sizes),effective_block_weights=float(sum(sizes)**2/np.dot(sizes,sizes)),
                positive_issues=len({r['issue'] for r in data if r['event']}) if events else None)


def support(obs,roster):
    receipts=[]
    for site,values in sorted(obs.items()):
        fit=sum(t<FIT_END for t in values); a=sum(CAL_END<t<=HALF for t in values); b=sum(HALF<t<=STOP for t in values)
        passes=fit>=1000 and a+b>=1000 and min(a,b)>0
        receipts.append(dict(site=site,training_hours=fit,development_h1_hours=a,development_h2_hours=b,eligible_primary=site in roster and passes))
        if site in roster and not passes: raise ValueError(f'Registered support failed for {site}')
    return receipts


def peer_features(local,peers,threshold=None):
    """Peers contain (distance in km, eligible history), never target values."""
    if not peers: return (0.,0.,0.,0.,0.),(0.,0.,0.),(0.,0.,0.)
    peers=sorted(peers,key=lambda p:p[0]); d=np.array([k for k,_ in peers]); histories=np.asarray([x for _,x in peers]); w=1./d
    delta=histories[:,0]-local[0]; change=histories[:,4]; acceleration=histories[:,4]-histories[:,5]
    regional=(float(delta.mean()),float(len(peers)),float(change.mean()),float(acceleration.mean()),
              float((histories[:,0]>threshold).mean()) if threshold is not None else 0.)
    nearest=(float(delta[0]),1.,float(change[0])); weighted=(float(np.average(delta,weights=w)),float(len(peers)),float(np.average(change,weights=w)))
    return regional,nearest,weighted


def histories(obs,issues,geometry):
    km={(s,t):hypot(*offset(geometry[s],geometry[t])) for s in geometry for t in geometry if s!=t}
    return {t:{sid:f for sid,o in obs.items() if (f:=history(o,t-HOUR)) is not None} for t in issues},km


def add_context(data,history_at,km,thresholds=None):
    result=[]
    for r in data:
        s=r['site']; peers=[(km[s,p],x) for p,x in history_at[r['issue']].items() if p!=s]
        matrix=peer_features(r['x'],peers,None if thresholds is None else thresholds.get(s))
        result.append(dict(r,**dict(zip(('regional','nearest','distance'),matrix,strict=True))))
    return result


def extra_point(fit,test,active,method):
    base=forecast(fit,test,active)
    for arm in method:
        a,b=(np.c_[design(s,active),[r['x'][:7] for r in s],[r[arm] for r in s]] for s in (fit,test))
        f,t=scale(a,b)
        base[arm+'_pm']=np.maximum(0.,Ridge(alpha=15).fit(f,[r['y'] for r in fit]).predict(t))
    return merge(test,base)


def operational_event(fit,cal,test,active,thresholds,model=True):
    result,cuts=event_predictions([dict(r,x=r['x'][:7]) for r in fit],[dict(r,x=r['x'][:7]) for r in cal],
                                  [dict(r,x=r['x'][:7]) for r in test],active,thresholds)
    if model:
        cs=cal+test; sets=(fit,cs)
        _,y,_=event_arrays(fit,thresholds); _,actual,_=event_arrays(cs,thresholds)
        a,b=(np.c_[design(data,active),[r['x'][:7] for r in data],[r['regional'] for r in data]] for data in sets)
        regional=logistic(a,y,b); n=len(cal); cutoff=false_alarm_cutoff(regional[:n],actual[:n]); cuts['regional_event']=cutoff
        for r,v in zip(result,regional[n:],strict=True):
            r['regional_event']=float(v); r['regional_event_alert']=bool(cutoff is not None and v>=cutoff)
    return result,cuts


def pairs(obs,geometry):
    result=[]; anomaly={}
    for sid,values in sorted(obs.items()):
        train={t:v for t,v in values.items() if t<FIT_END}; bins=defaultdict(list)
        for t,v in train.items(): bins[t.month,t.hour].append(v)
        mean={k:np.mean(v) for k,v in bins.items()}; anomaly[sid]={t:v-mean[t.month,t.hour] for t,v in train.items()}
    for ix,a in enumerate(sorted(anomaly)):
        for b in sorted(anomaly)[ix+1:]:
            for lag in range(-6,7):
                x=[]; y=[]
                for t,d in anomaly[a].items():
                    val=anomaly[b].get(t+lag*HOUR)
                    if val is not None: x.append(d); y.append(val)
                result.append(dict(from_site=a,to_site=b,distance_km=hypot(*offset(geometry[a],geometry[b])),lag_hours=lag,n=len(x),
                                   correlation=float(np.corrcoef(x,y)[0,1]) if len(x)>1 else None))
    return result


def prepare(obs,geometry):
    earliest=datetime(2020,1,1,tzinfo=UTC); dates=[earliest+i*HOUR for i in range(int((STOP-earliest)/HOUR))]
    p=panel(obs,dates,1); active=sorted(s['id'] for s in scope()['roster'])
    past,km=histories(obs,dates,geometry)
    # Only the new stations can enter scored target rows. Earlier monitors remain predictors.
    return [r for r in p if r['site'] in active],active,past,km


def gzip_csv(path,items):
    stream=io.StringIO(); writer=csv.DictWriter(stream,fieldnames=list(items[0]),lineterminator='\n'); writer.writeheader(); writer.writerows(items)
    tmp=path.with_suffix('.tmp'); tmp.write_bytes(gzip.compress(stream.getvalue().encode(),mtime=0)); tmp.replace(path)


def run():
    start=perf_counter(); rule=scope(); obs,receipts,_=monitor(); g={s['id']:s for s in sites()}
    aud=support(obs,{r['id'] for r in rule['roster']}); p,active,past,km=prepare(obs,g)
    gains=[]; boot=[]; events=[]; coverage=[]; episodes=[]; thresholds=[]; saved=[]; event_saved=[]; rolling=[]
    with threadpool_limits(limits=2):
        for lead in LEADS:
            fit,cal,test=ordered(p,lead); threshold={s:float(np.quantile([r['y'] for r in fit if r['site']==s],.9)) for s in active}
            fit,cal,test=(add_context(s,past,km,threshold) for s in (fit,cal,test)); n,m=len(fit),len(fit)+len(cal)
            data=extra_point(fit,fit+cal+test,active,('regional','nearest','distance')); f,c,t=data[:n],data[n:m],data[m:]
            event,cuts=operational_event(f,c,t,active,threshold); thresholds.append(dict(lead=lead,threshold=threshold,alert_cutoffs=cuts,fit=n,cal=m-n,test=len(t)))
            for name,d in [('all',t),('H1',[r for r in t if r['issue']<HALF]),('H2',[r for r in t if r['issue']>=HALF])]:
                e=[r for r in event if name=='all' or (name=='H1')==(r['issue']<HALF)]
                for arm in ('persistence','damped','ar','ar_peer','regional_pm','nearest_pm','distance_pm'):
                    gains.append(dict(lead=lead,fold=name,method=arm,**score(d,arm,'ar')))
                    if arm in ('ar_peer','regional_pm','nearest_pm','distance_pm'):
                        boot.append(dict(endpoint='concentration',lead=lead,fold=name,candidate=arm,reference='ar',
                            **blocked(d,[(r[arm]-r['y'])**2 for r in d],[(r['ar']-r['y'])**2 for r in d])))
                below=[r for r in e if not r['above_latest']]
                for arm in ('latest_rank','latest_cal','damped_event','history_event','regional_event'):
                    result=event_metrics(e,arm)
                    events.append(dict(lead=lead,fold=name,method=arm,**result,
                        below_brier=None if arm=='latest_rank' else float(np.mean([(r[arm]-r['event'])**2 for r in below]))))
                    if arm=='regional_event':
                        for ref in ('latest_cal','history_event'):
                            boot.append(dict(endpoint='below_latest_brier',lead=lead,fold=name,candidate=arm,reference=ref,
                                             **blocked(below,[(r[arm]-r['event'])**2 for r in below],[(r[ref]-r['event'])**2 for r in below],True)))
                    if name=='all' and arm!='latest_rank':
                        for idx in range(10):
                            group=[r for r in e if min(9,int(10*r[arm]))==idx]
                            if group: coverage.append(dict(lead=lead,method=arm,bin=idx,n=len(group),probability=float(np.mean([r[arm] for r in group])),observed_fraction=float(np.mean([r['event'] for r in group]))))
            for method in ('latest_cal','history_event','regional_event'):
                episodes.append(dict(lead=lead,method=method,**episode_scores(event,{s:obs[s] for s in active},threshold,1,lead,method)))
            saved.extend(t); event_saved.extend(event)
            if lead==6:
                fr,cr,tr=(rolling_target(s,obs) for s in (fit,cal,test)); n,m=len(fr),len(fr)+len(cr)
                preds=merge(fr+cr+tr,forecast(fr,fr+cr+tr,active)); warns,cut=operational_event(preds[:n],preds[n:m],preds[m:],active,dict.fromkeys(active,15.))
                rolling=[dict(lead=6,method=x,**event_metrics(warns,x)) for x in ('latest_rank','latest_cal','damped_event','history_event','regional_event')]
    for name,table in [('REGIONAL_SUPPORT',aud),('STATION_LAG_ASSOCIATIONS',pairs(obs,g)),('CONCENTRATION_RESULTS',gains),('REGIONAL_UNCERTAINTY',boot),
                       ('EVENT_RESULTS',events),('EVENT_RELIABILITY',coverage),('EPISODE_RESULTS',episodes),('ROLLING_RESEARCH_RESULTS',rolling)]:
        write_csv(OUT/f'V69_{name}.csv',table)
    gzip_csv(OUT/'V69_REGIONAL_PREDICTIONS.csv.gz',serial(saved)); gzip_csv(OUT/'V69_EVENT_PREDICTIONS.csv.gz',serial(event_saved))
    write_json(OUT/'V69_TRAINING_THRESHOLDS.json',thresholds)
    result=dict(seconds=perf_counter()-start,matched_rows=len(saved),event_metrics=len(events),outcome_stations=active,independent_targets=False)
    write_json(OUT/'V69_REGIONAL_EXECUTION.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__': run()
