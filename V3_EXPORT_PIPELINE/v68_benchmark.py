"""Frozen 2020 fit/calibration, 2021 transition and interval development panels."""

from collections import defaultdict
from datetime import UTC, datetime
import json
from math import ceil
from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from .v6_surface_pilot import write_json, write_csv
from .v6_surface_sources import HOUR
from .v66_events import false_alarm_cutoff
from .v67_short import LEADS, design, forecast, merge, panel, scale, serial
from .v68_inputs import OUT, monitor_inputs, scope

FIT_END=datetime(2020,10,1,tzinfo=UTC)
CAL_END=datetime(2021,1,1,tzinfo=UTC)
HALF=datetime(2021,7,1,tzinfo=UTC)
STOP=datetime(2022,1,1,tzinfo=UTC)


def blocked(items, loss, control, outcomes=False):
    ledger=defaultdict(lambda:defaultdict(lambda:np.zeros(3))); positive=set()
    for r,a,b in zip(items,loss,control,strict=True):
        t=r['issue']; ledger[t.month][(t.day-1)//7]+=(a,b,1)
        if outcomes and r['event']:
            positive.add(t)
    totals=np.zeros(3); draws=np.zeros((2000,3)); sizes=[]; random=np.random.default_rng(6807)
    for month in sorted(ledger):
        data=np.array([ledger[month][k] for k in sorted(ledger[month])]); totals+=data.sum(0)
        sizes.extend(data[:,2]); draws+=data[random.integers(len(data),size=(2000,len(data)))].sum(1)
    uncertainty=(np.quantile(1-draws[:,0]/draws[:,1],[.025,.975,1/120,119/120]) if
                 len(sizes)>=20 and sum(x>1 for x in map(len,ledger.values()))>=2 and np.all(draws[:,1]>0) else [None]*4)
    return dict(skill=float(1-totals[0]/totals[1]) if totals[1] else None,
                **dict(zip(('lower95','upper95','lower98_33','upper98_33'),(float(x) if x is not None else None for x in uncertainty),strict=True)),
                blocks=len(sizes),effective_weight_blocks=float(sum(sizes)**2/np.dot(sizes,sizes)),positive_issues=len(positive) if outcomes else None)


def ordered(panel_,lead):
    subset=[r for r in panel_ if r['lead']==lead]
    return ([r for r in subset if r['terminal']<FIT_END],
            [r for r in subset if FIT_END<=r['issue'] and r['terminal']<CAL_END],
            [r for r in subset if CAL_END<=r['issue'] and r['terminal']<=STOP])


def event_arrays(data,thresholds):
    limits=np.array([thresholds[r['site']] for r in data]); y=np.array([r['y'] for r in data]); latest=np.array([r['persistence'] for r in data])
    return limits,y>limits,latest>limits


def logistic(fit,targets,forecast_):
    if not targets.any() or targets.all():
        return np.full(len(forecast_),float(targets.mean()))
    x,y=scale(fit,forecast_)
    return LogisticRegression(C=.1,max_iter=200).fit(x,targets).predict_proba(y)[:,1]


def event_predictions(fit,cal,test,sites,thresholds):
    future=cal+test; bounds,targets,_=event_arrays(fit,thresholds); target_limits,truth,above=event_arrays(future,thresholds)
    all_sets=(fit,future); threshold_sets=(bounds,target_limits)
    base=[np.array([r['persistence'] for r in data])-q for data,q in zip(all_sets,threshold_sets,strict=True)]
    damp=[np.array([r['damped'] for r in data])-q for data,q in zip(all_sets,threshold_sets,strict=True)]
    features=[np.c_[design(data,sites),[r['x'] for r in data]] for data in all_sets]
    probs={name:logistic(a,targets,b) for name,(a,b) in [('latest_cal',(base[0][:,None],base[1][:,None])),
           ('damped_event',(damp[0][:,None],damp[1][:,None])),('history_event',features)]}
    n=len(cal); cutoff={k:false_alarm_cutoff(p[:n],truth[:n]) for k,p in probs.items()}
    result=[]
    for i,r in enumerate(test,start=n):
        actual=bool(truth[i]); present=bool(above[i]); state=('ongoing' if present else 'new') if actual else ('recovery' if present else 'normal')
        out=dict(r,threshold=float(target_limits[i]),event=actual,above_latest=present,state=state,latest_rank=float(base[1][i]),latest_alert=present)
        for k,p in probs.items():
            out[k]=float(p[i]); out[k+'_alert']=cutoff[k] is not None and bool(p[i]>=cutoff[k])
        result.append(out)
    return result,cutoff


def finite_quantile(values,prob):
    values=np.sort(values)
    return float(values[min(len(values),ceil((len(values)+1)*prob))-1])


def intervals(fit,cal,test,sites):
    fc,ft=(np.array([r['ar'] for r in data]) for data in (cal,test)); yc=np.array([r['y'] for r in cal]); err=yc-fc
    arms={}; lower,upper=np.quantile(err,[.1,.9]); arms['signed']=(ft+lower,ft+upper)
    arms['asymmetric']=(ft-finite_quantile(-err,.9),ft+finite_quantile(err,.9))
    cuts=np.unique(np.quantile([r['ar'] for r in fit],[.2,.4,.6,.8])); assignment=np.searchsorted(cuts,fc)
    residuals=[]
    for b in range(len(cuts)+1):
        local=err[assignment==b]
        shrink=len(local)/(len(local)+80)
        residuals.append(shrink*np.quantile(local,[.1,.9])+(1-shrink)*np.array([lower,upper]) if len(local) else [lower,upper])
    weighted=np.asarray(residuals)[np.searchsorted(cuts,ft)]
    arms['conditional']=(ft+weighted[:,0],ft+weighted[:,1])
    a,b=(np.c_[design(rows,sites),[r['x'] for r in rows]] for rows in (fit,cal+test)); y=np.array([r['y'] for r in fit]); n=len(cal)
    q=[HistGradientBoostingRegressor(loss='quantile',quantile=level,max_iter=80,max_leaf_nodes=9,min_samples_leaf=40,
            l2_regularization=2.,early_stopping=False,random_state=6807).fit(a,y).predict(b) for level in (.1,.9)]
    low,high=np.minimum(*q),np.maximum(*q); correction=max(0.,finite_quantile(np.maximum(low[:n]-yc,yc-high[:n]),.8))
    arms['cqr']=(low[n:]-correction,high[n:]+correction)
    return [{**r,**{f'{name}_{edge}':float(max(0.,values[j][i])) for name,values in arms.items() for j,edge in enumerate(('lo','hi'))}}
            for i,r in enumerate(test)]


def event_metrics(rows,method):
    y=np.array([r['event'] for r in rows],dtype=bool); latest=np.array([r['above_latest'] for r in rows]); new=~latest&y
    p=np.array([r[method] for r in rows]); alert=np.array([r['latest_alert' if method=='latest_rank' else method+'_alert'] for r in rows])
    def mean(a): return float(np.mean(a)) if len(a) else None
    return dict(n=len(y),events=int(y.sum()),positive_issues=len({r['issue'] for r in rows if r['event']}),new=int(new.sum()),
                ongoing=int((latest&y).sum()),recovery=int((latest&~y).sum()),normal=int((~latest&~y).sum()),
                ap=float(average_precision_score(y,p)) if y.any() else None,brier=mean((p-y)**2) if method!='latest_rank' else None,
                new_recall=mean(alert[new]),ongoing_recall=mean(alert[latest&y]),fpr=mean(alert[~y]),burden=mean(alert))


def episode_starts(series,threshold,begin,end):
    return [t for t in sorted(series) if begin<=t<end and series[t]>threshold and
            (prior:=series.get(t-HOUR)) is not None and prior<=threshold and
            (later:=series.get(t+HOUR)) is not None and later>threshold]


def episode_scores(rows,obs,thresholds,cadence,lead,method):
    key={(r['site'],r['issue']):r for r in rows}; first_alerts=[]; eligible=0
    for sid,series in obs.items():
        for t in episode_starts(series,thresholds[sid],CAL_END,STOP-HOUR):
            candidates=[key[sid,i] for h in range(1,min(lead,6)+1) if (i:=t-h*HOUR).hour%cadence==0 and (sid,i) in key and not key[sid,i]['above_latest'] and t<=key[sid,i]['terminal']]
            if not candidates: continue
            eligible+=1; alerted=[r['issue'] for r in candidates if r[method+'_alert']]
            if alerted: first_alerts.append((t-min(alerted))/HOUR)
    return dict(eligible=eligible,warned=len(first_alerts),detection=len(first_alerts)/eligible if eligible else None,
                median_warning_hours=float(np.median(first_alerts)) if first_alerts else None)


def interval_stats(rows,method):
    y=np.array([r['y'] for r in rows]); low,high=(np.array([r[method+'_'+key] for r in rows]) for key in ('lo','hi'))
    covered=(low<=y)&(y<=high); widths=high-low
    loss=widths+10*np.maximum(low-y,0)+10*np.maximum(y-high,0)
    return dict(n=len(y),coverage=float(covered.mean()),width=float(widths.mean()),winkler=float(loss.mean())),loss


def rolling_target(data,obs):
    windows=[]
    for r in data:
        s=obs[r['site']]; windows_=[[s.get(end-i*HOUR) for i in range(24)] for end in (r['terminal'],r['cutoff'])]
        if all(None not in w for w in windows_):
            target,present=map(np.mean,windows_); windows.append(dict(r,y=float(target),x=(float(present),*r['x'][1:])))
    return windows


def run():
    start=perf_counter(); spec=scope()['fresh_uk']; obs,_,_=monitor_inputs(); sites=sorted(obs)
    earliest=datetime(2020,1,1,tzinfo=UTC)
    dates=[earliest+i*HOUR for i in range(int((STOP-earliest)/HOUR))]
    p=panel(obs,dates,spec['delay_h']); event_rows=[]; interval_rows=[]; boot_rows=[]; episode_rows=[]; saved=[]; rolling=[]; config_rows=[]
    with threadpool_limits(limits=2):
        for lead in LEADS:
            fit,cal,test=ordered(p,lead)
            if len(fit)<spec['min_fit_cases'] or len(cal)<spec['min_calibration_cases']:
                raise ValueError('Fresh development support insufficient')
            pred=forecast(fit,fit+cal+test,sites); fitted=merge(fit+cal+test,pred)
            n,m=len(fit),len(fit)+len(cal); f,c,t=fitted[:n],fitted[n:m],fitted[m:]
            thresholds={s:float(np.quantile([r['y'] for r in f if r['site']==s],.9)) for s in sites}
            event,cuts=event_predictions(f,c,t,sites,thresholds); interval=intervals(f,c,event,sites)
            config_rows.append(dict(lead=lead,thresholds=thresholds,probability_cutoffs=cuts,fit=len(f),cal=len(c),test=len(t)))
            saved.extend(interval)
            for cadence in (1,3):
                sample=[r for r in interval if r['issue'].hour%cadence==0]
                for fold,pick in [('all',sample),('H1',[r for r in sample if r['issue']<HALF]),('H2',[r for r in sample if r['issue']>=HALF])]:
                    for method in ('latest_rank','latest_cal','damped_event','history_event'):
                        event_rows.append(dict(lead=lead,cadence=cadence,fold=fold,method=method,**event_metrics(pick,method)))
                    if fold=='all':
                        below=[r for r in pick if not r['above_latest']]; y=np.array([r['event'] for r in below])
                        for method in ('damped_event','history_event'):
                            a,b=([r[k] for r in below] for k in (method,'latest_cal'))
                            boot_rows.append(dict(panel='latest_below',lead=lead,cadence=cadence,candidate=method,reference='latest_cal',
                                **blocked(below,(a-y)**2,(b-y)**2,True)))
                if lead<=6:
                    for method in ('latest','latest_cal','history_event'):
                        episode_rows.append(dict(lead=lead,cadence=cadence,method=method,**episode_scores(sample,obs,thresholds,cadence,lead,method)))
            masks={'all':interval,'events':[r for r in interval if r['event']], 'nonevents':[r for r in interval if not r['event']],
                   'H1':[r for r in interval if r['issue']<HALF],'H2':[r for r in interval if r['issue']>=HALF]}
            for label,months in [('DJF',(12,1,2)),('MAM',(3,4,5)),('JJA',(6,7,8)),('SON',(9,10,11))]:
                masks[label]=[r for r in interval if r['issue'].month in months]
            for label,pick in masks.items():
                if not pick: continue
                _,ref=interval_stats(pick,'signed')
                for method in ('signed','asymmetric','conditional','cqr'):
                    metric,loss=interval_stats(pick,method)
                    interval_rows.append(dict(lead=lead,stratum=label,method=method,**metric))
                    if label=='all' and method!='signed':
                        boot_rows.append(dict(panel='interval_score',lead=lead,cadence=1,candidate=method,reference='signed',**blocked(pick,loss,ref)))
            if lead==24:
                f,c,t=(rolling_target(r,obs) for r in (fit,cal,test)); n,m=len(f),len(f)+len(c)
                rows=merge(f+c+t,forecast(f,f+c+t,sites)); event,cut=event_predictions(rows[:n],rows[n:m],rows[m:],sites,dict.fromkeys(sites,15.))
                config_rows.append(dict(lead='rolling24',thresholds=dict.fromkeys(sites,15.),probability_cutoffs=cut,fit=len(f),cal=len(c),test=len(t)))
                for method in ('latest_rank','latest_cal','damped_event','history_event'):
                    rolling.append(dict(method=method,**event_metrics(event,method)))
                write_csv(OUT/'V68_ROLLING_24H_PREDICTIONS.csv',serial(event))
    for name,values in [('TRANSITION_RESULTS',event_rows),('INTERVAL_RESULTS',interval_rows),('PAIRED_UNCERTAINTY',boot_rows),
                        ('EPISODE_RESULTS',episode_rows),('FRESH_PREDICTIONS',serial(saved)),('ROLLING_24H_RESULTS',rolling)]:
        write_csv(OUT/f'V68_{name}.csv',values)
    write_json(OUT/'V68_TRAINING_CUTOFFS.json',config_rows)
    receipt=dict(seconds=perf_counter()-start,matched_rows=len(saved),event_metric_rows=len(event_rows),interval_metric_rows=len(interval_rows),
                 scope='2020 fit/calibration and 2021 fixed development',independent_opened=False)
    write_json(OUT/'V68_FRESH_EXECUTION.json',receipt); print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    run()
