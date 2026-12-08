"""Chronological rare-event probabilities, reliability and quantile diagnostics."""

from collections import defaultdict
import json
from math import sqrt
from time import perf_counter

import numpy as np
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from threadpoolctl import threadpool_limits

from .v6_surface_pilot import write_csv, write_json
from .v66_common import HOURS, OUT, calendar, scope
from .v66_history import aurn, build_panel, design, interval, split_sets


ARMS=('calendar','history','hgb_event','calibrated_blend','quantile_cdf')


def standardize(train,*others):
    center=train.mean(0); scale=train.std(0); scale[scale==0]=1
    return [(a-center)/scale for a in (train,*others)]


def logistic(x,y,*future):
    if len(set(y))==1:
        p=(sum(y)+.5)/(len(y)+1)
        return [np.full(len(g),p) for g in future]
    model=LogisticRegression(C=1,max_iter=500).fit(x,y)
    return [model.predict_proba(g)[:,1] for g in future]


def false_alarm_cutoff(prob,events):
    negative=sorted(prob[~events],reverse=True)
    if not negative:
        return None
    return float(np.nextafter(negative[int(len(negative)*.1)],np.inf))


def compute_parts(train, cal, test, sites):
    # All conditional scales and classifiers are estimated inside the fitting partition.
    a,b,c=(design(g,sites) for g in (train,cal,test))
    h=[np.array([r['x'] for r in g]) for g in (train,cal,test)]
    context=[np.c_[q,p[:,:12]] for q,p in zip((a,b,c),h,strict=True)]
    values=[np.array([r['pm25'] for r in g]) for g in (train,cal,test)]
    raw_q=[]
    for q in (.1,.5,.9):
        model=HistGradientBoostingRegressor(loss='quantile',quantile=q,max_iter=80,max_leaf_nodes=15,min_samples_leaf=24,
            l2_regularization=2,early_stopping=False,random_state=6601)
        model.fit(context[0],values[0])
        raw_q.append([model.predict(f) for f in context[1:]])
    quantiles=[np.maximum(0,np.sort(np.asarray([row[i] for row in raw_q]).T,axis=1)) for i in (0,1)]
    return (values,standardize(a,b,c),standardize(*[np.c_[q,p[:,:4]] for q,p in zip((a,b,c),h,strict=True)]),context,quantiles)


def score_event(train,cal,test,sites,parts,name,threshold):
    values,calendars,histories,context,quantiles=parts
    limits=[np.array([threshold[r['site']] for r in g]) for g in (train,cal,test)]
    truths=[y>limit if name!='p90' else y>=limit for y,limit in zip(values,limits,strict=True)]
    yc,yt=truths[1:]; y=truths[0]
    pc,pt=logistic(calendars[0],y,*calendars[1:]); hc,ht=logistic(histories[0],y,*histories[1:])
    if len(set(y))>1:
        classifier=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,min_samples_leaf=24,l2_regularization=2,
            early_stopping=False,random_state=6601).fit(context[0],y)
        gc,gt=[classifier.predict_proba(a)[:,1] for a in context[1:]]
    else:
        gc,gt=hc,ht
    raw_blend=[np.clip((u+v)/2,1e-6,1-1e-6) for u,v in ((hc,gc),(ht,gt))]
    fit_blend,test_blend=[logit(v).reshape(-1,1) for v in raw_blend]
    bc,bt=logistic(fit_blend,yc,fit_blend,test_blend)
    scales=[np.maximum(.15,(q[:,2]-q[:,0])/(2*np.log(9))) for q in quantiles]
    qc,qt=[expit((q[:,1]-p)/s) for q,p,s in zip(quantiles,limits[1:],scales,strict=True)]
    calibration=dict(zip(ARMS,(pc,hc,gc,bc,qc),strict=True)); out=dict(zip(ARMS,(pt,ht,gt,bt,qt),strict=True))
    cuts={name:false_alarm_cutoff(p,yc) for name,p in calibration.items()}
    results=[]
    for i,r in enumerate(test):
        sample=dict({k:v for k,v in r.items() if k!='x'},actual_event=int(yt[i]),event=name,threshold=float(limits[2][i]),
            q10=float(quantiles[1][i,0]),q50=float(quantiles[1][i,1]),q90=float(quantiles[1][i,2]))
        for model in ARMS:
            sample[model]=float(out[model][i]); sample[model+'_decision']=int(cuts[model] is not None and out[model][i]>=cuts[model])
        results.append(sample)
    return results,dict(event=name,training_positives=int(y.sum()),calibration_positives=int(yc.sum()),
                       calibration_rows=len(yc),limits=threshold,probability_cutoffs=cuts)


def summaries(rows,settings,mode='daily'):
    metrics,reliability,curve,quantile,unc=[],[],[],[],[]
    events=sorted({x['event'] for x in rows}); folds=sorted({x['fold'] for x in rows})
    for e in events:
        for f in ('all',*folds):
            for h in ('all',*HOURS):
                group=[r for r in rows if f in ('all',r['fold']) and h in ('all',r['lead']) and r['event']==e]
                if not group: continue
                y=np.array([r['actual_event'] for r in group],dtype=bool); n=len(group)
                origin_count=len({r['issue_utc'] for r in group if r['actual_event']})
                labels=dict(event=e,fold=f,lead=h,n=n,events=int(y.sum()),positive_origins=origin_count,
                            positive_origin_floor_met=origin_count>=settings['minimum_positive_origins'])
                if f=='all':
                    truth=np.array([r['pm25'] for r in group]); q=np.array([[r[k] for k in ('q10','q50','q90')] for r in group])
                    widths=q[:,2]-q[:,0]; errors=truth[:,None]-q; loss=np.maximum(errors*np.array([.1,.5,.9]),-errors*np.array([.9,.5,.1]))
                    quantile.append(dict(labels,coverage_80=float(np.mean((truth>=q[:,0])&(truth<=q[:,2]))),
                        width=float(widths.mean()),q10_pinball=float(loss[:,0].mean()),q50_pinball=float(loss[:,1].mean()),
                        q90_pinball=float(loss[:,2].mean()),observed_p99=float(np.quantile(truth,.99)),
                        median_p99=float(np.quantile(q[:,1],.99)),tail_peak_bias=float(np.mean(q[y,1]-truth[y])) if y.any() else None,
                        event_tail_rmse=sqrt(float(np.mean((q[y,1]-truth[y])**2))) if y.any() else None))
                ref=np.array([r['calendar'] for r in group]); bs0=float(np.mean((ref-y)**2))
                for m in ARMS:
                    p=np.array([r[m] for r in group]); d=np.array([r[m+'_decision'] for r in group],dtype=bool)
                    tp=int((d&y).sum()); fp=int((d&~y).sum()); error=float(np.mean((p-y)**2))
                    metrics.append(dict(labels,model=m,AP=float(average_precision_score(y,p)) if y.any() else None,
                        brier=error,brier_skill=1-error/bs0 if bs0 else None,recall=tp/int(y.sum()) if y.any() else None,
                        false_alarm_rate=fp/int((~y).sum()) if not y.all() else None,hits=tp,false_alarms=fp,
                        frequency=float(y.mean()),mean_probability=float(p.mean())))
                    if f!='all':
                        continue
                    groups=np.minimum((p*10).astype(int),9)
                    for b in range(10):
                        yes=groups==b
                        reliability.append(dict(event=e,lead=h,model=m,bin=b,n=int(yes.sum()),
                            probability=float(p[yes].mean()) if yes.any() else None,observed=float(y[yes].mean()) if yes.any() else None))
                    if y.any() and not y.all():
                        precision,recall,cuts=precision_recall_curve(y,p)
                        curve.extend(dict(event=e,lead=h,model=m,precision=float(v),recall=float(w),threshold=float(cuts[k]) if k<len(cuts) else None)
                                     for k,(v,w) in enumerate(zip(precision,recall,strict=True)))
                if y.any() and not y.all():
                    paired=[dict(r,pm25=r['actual_event']) for r in group]
                    unc.append(dict(labels,**interval(paired,'calibrated_blend','history',mode)))
    return metrics,reliability,curve,quantile,unc


def ordered_calibration(tr):
    calendar=sorted({r['issue_utc'] for r in tr})
    cutoff=calendar[int(.75*len(calendar))]
    return ([r for r in tr if r['target_end_utc']<=cutoff], [r for r in tr if r['issue_utc']>=cutoff])


def run():
    start=perf_counter(); spec=scope(); settings=spec['events']; data=aurn(); sites=sorted(data)
    dates=calendar((2022,2023),range(1,13),*spec['uk']['issue_days'])
    panel=build_panel(data,dates)
    forecasts=[]; calib=[]
    with threadpool_limits(limits=2):
        for fold in spec['uk']['folds']:
            tr,vt=split_sets(panel,fold)
            for h in HOURS:
                train,cal=ordered_calibration([r for r in tr if r['lead']==h]); val=[r for r in vt if r['lead']==h]
                packs=compute_parts(train,cal,val,sites)
                thresholds={'p90':{s:float(np.quantile([r['pm25'] for r in train if r['site']==s],.9)) for s in sites},
                    **{f'gt{x}':{s:x for s in sites} for x in settings['uk_research_thresholds']}}
                for name,values in thresholds.items():
                    p,notes=score_event(train,cal,val,sites,packs,name,values)
                    forecasts.extend(dict(row,fold=fold['begin']) for row in p)
                    calib.append(dict(fold=fold['begin'],lead=h,calibration_first=cal[0]['issue_utc'],**notes))
    result=summaries(forecasts,settings)
    for label,data in zip(('METRICS','RELIABILITY','PR_CURVES','QUANTILES','UNCERTAINTY'),result,strict=True):
        write_csv(OUT/f'UK_EVENTS_{label}.csv',data)
    write_csv(OUT/'UK_EVENTS_PREDICTIONS.csv',forecasts)
    write_json(OUT/'UK_EVENTS_TRAINING_CALIBRATION.json',calib)
    status=dict(target_rows=len(panel),predictions=len(forecasts),wall_seconds=perf_counter()-start)
    write_json(OUT/'UK_EVENTS_EXECUTION.json',status)
    print(json.dumps(status),flush=True)


if __name__=='__main__':
    run()
