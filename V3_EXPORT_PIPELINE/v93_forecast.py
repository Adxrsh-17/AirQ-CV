"""Matched hourly NO2 competition, history ablations, and warning support."""

from collections import Counter
from time import perf_counter,process_time

import numpy as np
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .contract import ROOT
from .v76_ads import atomically,sealed_scope
from .v78_roster import write_csv
from .v84_verify import table
from .v90_ads import OUT as V90
from .v90_forecast import DAY,HOUR,PROTOCOL,clock,dates,match,score
from .v91_kernel import OUT as V91
from .v92_forecast import (OUT as V92,alarm_cut,archived_stations,extra,lagpoint,seasonal_clock,
                            slope,simultaneous,effect)

OUT = ROOT/'experiments/AIRQ_ASTRA_V9_3_MATCHED_COMPETITION_20261207'
RULES = OUT/'V93_PROTOCOL.json'
ARMS = ('diurnal_climatology','persistence','damped','local_sparse','regional_sparse',
        'local_dense','regional_dense','adaptive_innovation')
PAIRS = (('adaptive_innovation','regional_dense'),('adaptive_innovation','local_dense'),
         ('regional_dense','regional_sparse'),('local_dense','local_sparse'),('regional_dense','local_dense'))
LAGS = (0,1,2,3,5,24,48,72)


def schedule(interval,h):
    a,b = map(clock,interval)
    return [d for d in dates(a+4*DAY,b) if d+(9+h)*HOUR<b]


def complete(data,days,plan,h,delays):
    rows=[]
    for r in match(data,days,tuple(data),dict(plan,lead_hours=h)):
        end = r['origin']
        local = data[r['site']]
        if not r['peers'] or any(end-i*HOUR not in local for i in (0,1,2)):
            continue
        r['recent']=[local[end-i*HOUR] for i in (2,1,0)]
        r['clocks']={}
        for d in delays:
            when = [end-(i+d//60)*HOUR for i in LAGS]
            if all(t in local for t in when):
                r['clocks'][d] = [local[t] for t in when]
        if len(r['clocks'])==len(delays):
            rows.append(r)
    return rows


def innovations(history,scale):
    z = np.clip(np.array([history[0]-np.median(history[-3:]),history[0]-history[1],
                         history[0]-history[3]])/scale,-4.,4.)
    a,b,c=z
    return [a,b,c,a*abs(a),a*b,a*c]


def xmatrix(rows,sites,delay,kind,scale):
    fields = []
    for r in rows:
        origin=r['origin']
        angle=2*np.pi*(origin.timetuple().tm_yday-1)/365.25
        x=[float(r['site']==s) for s in sites]+[np.sin(angle),np.cos(angle),float(origin.weekday()>=5)]
        x.extend(r['local']+extra(r,delay))
        if kind.startswith('regional') or kind=='adaptive_innovation':
            available = [v for peer,v in r['peers'].items() if peer in sites]
            x+=[len(available),*(np.mean(available,axis=0) if available else
                                 [r['local'][i] for i in (0,1,3)])]
        if 'dense' in kind or kind=='adaptive_innovation':
            x+=r['clocks'][delay]
        if kind=='adaptive_innovation':
            x+=innovations(r['clocks'][delay],scale)
        fields.append(x)
    return np.asarray(fields)


def predict(train,test,sites,delay,holdout=False):
    y=np.array([r['y'] for r in train])
    scale=max(1.,float(np.median([abs(r['clocks'][delay][0]-r['clocks'][delay][1]) for r in train])))
    names=ARMS[5:] if holdout else ARMS[3:]
    for kind in names:
        reg=make_pipeline(StandardScaler(),Ridge(alpha=15))
        reg.fit(xmatrix(train,sites,delay,kind,scale),y)
        for r,p in zip(test,reg.predict(xmatrix(test,sites,delay,kind,scale)),strict=True):
            r[kind]=float(p)
    if not holdout:
        climate=seasonal_clock(train)
        centered=np.array([a-b for a,b in (lagpoint(r,delay,climate) for r in train)])
        decay=slope(centered,y-np.array([climate(r['site'],r['label']) for r in train]))
        for r in test:
            b=climate(r['site'],r['label'])
            now,normal=lagpoint(r,delay,climate)
            r.update(diurnal_climatology=b,persistence=now,damped=b+decay*(now-normal))
    return scale


def endpoint(known,actual,target,p90):
    risk=known<p90
    high=target>=p90
    return risk,high,actual<p90 and high,actual>=p90


def episodes(rows):
    dated=sorted({clock(r['day']) for r in rows if r['risk'] and r['onset']})
    return int(bool(dated))+sum((b-a).days>2 for a,b in zip(dated,dated[1:]))


def warning_arm(sets,sites,h,folds):
    train,cal=sets['fit'],sets['calibration']
    q={s:float(np.quantile([r['y'] for r in train if r['site']==s],.9)) for s in sites}
    for split,rows in sets.items():
        for r in rows:
            r['p90']=q[r['site']]
            # Withheld 09 is used only for labels here. New prediction uses only 60-min design.
            r['risk'],r['high'],r['onset'],r['issue_high']=endpoint(r['recent'][1],r['recent'][2],r['y'],r['p90'])
    counts=[]
    metrics=[]
    results=[]
    for name,rows in sets.items():
        floor={'fit':40,'calibration':20}.get(name,20)
        onset=sum(r['risk'] and r['onset'] for r in rows)
        count=episodes(rows)
        counts.append(dict(lead=h,split=name,matched_rows=len(rows),high_count=sum(r['high'] for r in rows),
                           onset_cases=onset,episode_blocks=count,minimum_blocks=floor,additional_required=max(0,floor-count)))
    passed=all(r['additional_required']==0 for r in counts)
    residual=np.array([r['y']-r['regional_dense'] for r in cal])
    lo,hi=np.quantile(residual,[.05,.95])
    for name in folds:
        rows=sets[name]
        high=[r for r in rows if r['high']]
        peak=[max((r for r in rows if r['site']==s),key=lambda r:r['y']) for s in sites]
        ordinary=[r for r in rows if not r['high']]
        coverage=lambda sel:np.mean([r['regional_dense']+lo<=r['y']<=r['regional_dense']+hi for r in sel]) if sel else None
        metrics.append(dict(lead=h,fold=name,high_n=len(high),high_bias=np.mean([r['regional_dense']-r['y'] for r in high]) if high else None,
                            peak_mae=np.mean([abs(r['regional_dense']-r['y']) for r in peak]),high_coverage90=coverage(high),
                            ordinary_coverage90=coverage(ordinary),all_coverage90=coverage(rows),width90=float(hi-lo),
                            hidden_current_high=sum(r['risk'] and r['issue_high'] for r in rows)))
    if not passed:
        return counts,metrics,results
    fit=[r for r in train if r['risk']]
    calibration=[r for r in cal if r['risk']]
    lidar=make_pipeline(StandardScaler(),LogisticRegression(C=.5,max_iter=500))
    lidar.fit(xmatrix(fit,sites,60,'regional_dense',1.),[r['onset'] for r in fit])
    response=lambda rows:lidar.predict_proba(xmatrix(rows,sites,60,'regional_dense',1.))[:,1]
    exceed=lambda rows:np.array([np.mean(residual>=r['p90']-r['regional_dense']) for r in rows])
    for name,model in [('residual_exceedance',exceed),('direct_endpoint_logit',response)]:
        cutoff=alarm_cut(model(calibration),[r['onset'] for r in calibration])
        for fold in folds:
            rows=[r for r in sets[fold] if r['risk']]
            y=np.array([r['onset'] for r in rows],bool)
            p=model(rows)
            alert=p>=cutoff
            bins=[]
            for low in np.linspace(0.,.8,5):
                mask=(p>=low)&(p<=1 if low>=.8 else p<low+.2)
                bins.append(dict(lo=low,count=int(mask.sum()),prob=float(p[mask].mean()) if mask.any() else None,
                                 observed=float(y[mask].mean()) if mask.any() else None))
            results.append(dict(lead=h,fold=fold,method=name,n=len(y),n_onset=int(y.sum()),
                average_precision=float(average_precision_score(y,p)),brier=float(np.mean((p-y)**2)),
                recall=float(alert[y].mean()),precision=float(y[alert].mean()) if alert.any() else None,
                fpr=float(alert[~y].mean()),false_alarms=int(sum(alert & ~y)),reliability=bins))
    return counts,metrics,results


def exposed_days():
    frames=(V90/'V90_FRANCE_NO2_MATCHED_PREDICTIONS.csv',V91/'V91_FRESH_PREDICTIONS.csv',
            V92/'V92_PREDICTIONS.csv')
    return {r['day'] for path in frames for r in table(path)}


def run():
    start,cpu=perf_counter(),process_time()
    registered,pin=sealed_scope(RULES)
    cohort=registered['cohort']
    sites=tuple(cohort['sites'])
    plan,_=sealed_scope(PROTOCOL)
    ends=dict(fit=cohort['fit'],calibration=cohort['calibration'],**cohort['folds'])
    previous=exposed_days()
    for fold,interval in cohort['folds'].items():
        if any(day.date().isoformat() in previous for day in schedule(interval,max(registered['horizons']))):
            raise ValueError('Previously evaluated weather/delay dates are in fresh cohort')
    data,receipt=archived_stations(cohort,plan)
    metric,predictions,hold,warning_support,coverage,warning_models,admission=[],[],[],[],[],[],[]
    effects=[]
    delays=registered['simulated_delays_minutes']
    folds=tuple(cohort['folds'])
    for h in registered['horizons']:
        calendar={k:schedule(a,h) for k,a in ends.items()}
        all_rows={k:complete(data,days,plan,h,delays) for k,days in calendar.items()}
        for k,rows in all_rows.items():
            count=Counter(r['site'] for r in rows)
            n=len({r['day'] for r in rows})
            floor={'fit':180,'calibration':120}.get(k,60)
            admission.append(dict(lead=h,split=k,site_dates=count,distinct_dates=n,matched_cases=len(rows)))
            if min(count.get(s,0) for s in sites)<floor or (k in folds and n<100):
                raise ValueError(f'Insufficient matched support for lead {h} and phase {k}')
        train=all_rows['fit']
        for d in delays:
            # Each arm receives a fresh row dictionary; predictor histories are immutable.
            sets={k:[dict(r) for r in rows] for k,rows in all_rows.items()}
            val=[r for k in folds for r in sets[k]]
            with threadpool_limits(limits=1):
                predict(train,sets['calibration']+val,sites,d)
            for f in folds:
                group=sets[f]
                metric.extend(dict(panel='chronology',fold=f,lead=h,delay=d,method=m,**score(group,m,'regional_dense')) for m in ARMS)
                predictions.extend(dict(fold=f,lead=h,delay=d,site=r['site'],day=r['day'],y=r['y'],
                                        **{m:r[m] for m in ARMS}) for r in group)
                for a,b in PAIRS:
                    vector,n=effect(group,calendar[f],a,b,'MSE',False)
                    effects.append((dict(cohort='chronology',fold=f,lead=h,delay=d,candidate=a,baseline=b),vector,n))
            if d==60:
                with threadpool_limits(limits=1):
                    counts,bounds,results=warning_arm(sets,sites,h,folds)
                warning_support+=counts
                coverage+=bounds
                warning_models+=results
        for excluded in registered['holdout']['sites']:
            fit=[r for r in train if r['site']!=excluded]
            held={f:[dict(r) for r in all_rows[f] if r['site']==excluded] for f in folds}
            if any(len(group)<50 for group in held.values()):
                raise ValueError('Held site support gate missed')
            roster=tuple(s for s in sites if s!=excluded)
            with threadpool_limits(limits=1):
                predict(fit,[r for group in held.values() for r in group],roster,60,holdout=True)
            for f,g in held.items():
                metric.extend(dict(panel=excluded,fold=f,lead=h,delay=60,method=m,**score(g,m,'regional_dense')) for m in ARMS[5:])
                hold.extend(dict(panel=excluded,fold=f,lead=h,site=r['site'],day=r['day'],y=r['y'],
                                 **{m:r[m] for m in ARMS[5:]}) for r in g)
                for a,b in PAIRS[:2]:
                    vector,n=effect(g,calendar[f],a,b,'MSE',False)
                    effects.append((dict(cohort=excluded,fold=f,lead=h,delay=60,candidate=a,baseline=b),vector,n))
        for f in folds:
            matched=[r for r in predictions if r['lead']==h and r['fold']==f]
            by={d:{(r['day'],r['site']):r for r in matched if r['delay']==d} for d in delays}
            for new,old in ((0,60),(60,120),(120,180),(60,180)):
                group=[dict(by[new][key],old_dense=r['regional_dense']) for key,r in by[old].items()]
                array,n=effect(group,calendar[f],'regional_dense','old_dense','MSE',False)
                effects.append((dict(cohort='chronology',fold=f,lead=h,delay=new,candidate='regional_dense',
                                     baseline=f'regional_dense_delay_{old}'),array,n))
    confidence=simultaneous(effects,registered['uncertainty'],0)
    promotions={}
    for h in registered['horizons']:
        relevant=[r for r in confidence if r['lead']==h and r['candidate']=='adaptive_innovation' and r['delay']==60]
        core=[r for r in relevant if r['cohort']=='chronology']
        held=[r for r in relevant if r['cohort']!='chronology']
        stress=[r for r in confidence if r['lead']==h and r['candidate']=='adaptive_innovation'
                and r['baseline']=='regional_dense' and r['delay'] in (120,180)]
        comparisons=[r for r in metric if r['lead']==h and r['panel']=='chronology' and r['delay']==60]
        better=all(next(r['rmse_ug_m3'] for r in comparisons if r['fold']==f and r['method']=='adaptive_innovation')
                   < min(r['rmse_ug_m3'] for r in comparisons if r['fold']==f and r['method']!='adaptive_innovation') for f in folds)
        promotions[h]=bool(len(core)==12 and all(r['skill']>=.05 and r['lo95'] is not None and r['lo95']>0 for r in core)
                           and held and all(r['skill']>0 for r in held) and stress and all(r['skill']>0 for r in stress) and better)
    elapsed,cp=perf_counter()-start,process_time()-cpu
    if elapsed>registered['budget']['max_wall_seconds'] or cp>registered['budget']['max_cpu_seconds']:
        raise ValueError('Run exceeded bounded compute')
    for name,r in [('METRICS',metric),('PREDICTIONS',predictions),('HOLDOUT_PREDICTIONS',hold),
                   ('UNCERTAINTY',confidence),('WARNING_SUPPORT',warning_support),('PEAK_INTERVAL_METRICS',coverage)]:
        write_csv(OUT/f'V93_{name}.csv',r)
    atomically(OUT/'V93_SOURCE_AND_SUPPORT.json',dict(receipts=receipt,support=admission,config_sha256=pin,
               prior_dates_screened=len(previous),protected_targets=0))
    result=dict(configuration_sha256=pin,main_rows=len(predictions),holdout_rows=len(hold),forecast_metric_rows=len(metric),
                paired_interval_rows=len(confidence),concentration_promotion=promotions,warning_model_results=warning_models,
                warning_model_fitted_leads=sorted({x['lead'] for x in warning_models}),cpu_seconds=cp,wall_seconds=elapsed,
                data_requests=0,added_openaq=0,protected_targets=0)
    atomically(OUT/'V93_EXECUTION.json',result)
    return result


if __name__=='__main__':
    print(run())
