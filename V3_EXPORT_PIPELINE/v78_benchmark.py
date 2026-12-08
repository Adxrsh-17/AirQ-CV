"""Run the sealed French chronological benchmark on identical retrospective supports."""

from collections import defaultdict
import csv
from datetime import UTC, datetime, timedelta
import gzip
import json
from math import isfinite
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .contract import digest
from .v76_ads import atomically, sealed_scope
from .v76_qualification import checked_asset
from .v77_cams import OUT as V77, private as prior_private
from .v77_france_acquire import vetted_receipt
from .v77_french_benchmark import read_forecasts
from .v77_french_targets import verified_hour
from .v78_acquisition import OUT, PREFLIGHT, private
from .v78_roster import HOUR, DAY, V77_PLAN, available_days, inputs, write_csv

PROTOCOL=OUT/'V78_BENCHMARK_PROTOCOL.json'
METHODS=('raw','mos','climatology','persistence','history_ridge','raw_fusion','mos_residual')
HISTORY_HOURS=(6,5,3,-18,-66)
FOLDS=('winter','summer')


def available_history(issue,observed):
    if issue.hour!=9:
        raise ValueError('Unexpected benchmark origin')
    midnight=issue-9*HOUR
    values=tuple(observed.get(midnight+h*HOUR,np.nan) for h in HISTORY_HOURS)
    return values if all(map(isfinite,values)) else None


def load_observations(path,site,periods):
    conditions=[[('End','>=',datetime.fromisoformat(a)-3*DAY),
                 ('End','<=',datetime.fromisoformat(b)+DAY+HOUR)] for a,b in periods.values()]
    columns=['Samplingpoint','Pollutant','Unit','AggType','Start','End','Validity','Verification','Value']
    result={}
    for row in pq.read_table(path,columns=columns,filters=conditions).to_pylist():
        entry=verified_hour(row,site)
        if entry is not None:
            when,value=entry
            if when in result:
                raise ValueError('Duplicate E1a verified target')
            result[when]=value
    return result


def dataset(plan,pre_scope,pre_pin):
    source,pin=sealed_scope(V77_PLAN)
    sites=plan['groups']['south']+plan['groups']['north']
    coords=plan['coords_deg']
    point={}
    for file,cycles in inputs(pre_scope,pre_pin):
        predicted,_=read_forecasts(file,cycles,sites,coords)
        if point.keys()&predicted.keys():
            raise ValueError('Duplicate cross-file prediction')
        point.update(predicted)
    histories={}
    for site in sites:
        if site in source['stations']['north']+source['stations']['south']:
            record=vetted_receipt(V77/f'V77_EEA_{site}.json',prior_private(),pin)
            path=prior_private()/record['file']
        else:
            record=json.loads((OUT/f'V78_EEA_{site}.json').read_bytes())
            if record['scope_sha256']!=pre_pin:
                raise ValueError('Supplemental E1a archive differs')
            path=checked_asset(private(),record)
        histories[site]=load_observations(path,site,plan['dates'])
    expected={}
    with (OUT/'V78_FINAL_MATCHED_PREFLIGHT.csv').open(encoding='utf-8',newline='') as stream:
        for row in csv.DictReader(stream):
            expected[row['site'],row['fold'],int(row['lead_hours'])]=int(row['paired_history'])
    panels={}
    for fold,period in plan['dates'].items():
        for lead in plan['leads_hours']:
            matched=[]
            days=sorted(available_days(period,lead))
            for day in days:
                issue=datetime.fromisoformat(day).replace(tzinfo=UTC)+9*HOUR
                target=issue+lead*HOUR
                for site in sites:
                    history=histories[site]
                    h=available_history(issue,history)
                    raw=point.get((day,site,9+lead,'raw'),np.nan)
                    mos=point.get((day,site,9+lead,'mos'),np.nan)
                    truth=history.get(target,np.nan)
                    if h is not None and all(map(isfinite,(raw,mos,truth))):
                        matched.append(dict(issue=day,site=site,lead=lead,valid_end=target.isoformat(),y=truth,
                                            raw=raw,mos=mos,history=h,following=history.get(target+HOUR,np.nan)))
            for site in sites:
                observed=sum(r['site']==site for r in matched)
                if observed!=expected[site,fold,lead]:
                    raise ValueError('Numerical panel does not reproduce its availability preflight')
            panels[fold,lead]=matched
    return panels


def features(row,method):
    current,previous,multihour,day,three_day=row['history']
    history=(current,previous,multihour,day,three_day)
    if method=='history_ridge':
        return history
    if method=='raw_fusion':
        return (*history,row['raw'])
    return (current-row['mos'],current-multihour,current-day,day-three_day,row['raw']-row['mos'])


def predictors(fit,alpha):
    fitted={}
    for method in ('history_ridge','raw_fusion','mos_residual'):
        model=make_pipeline(StandardScaler(),Ridge(alpha=alpha))
        y=np.array([r['y']-(r['mos'] if method=='mos_residual' else 0.) for r in fit])
        model.fit([features(r,method) for r in fit],y)
        fitted[method]=model
    own=defaultdict(list)
    for row in fit:
        own[row['site']].append(row['y'])
    climate={site:float(np.mean(y)) for site,y in own.items()}
    boundaries={site:float(np.quantile(y,0.90)) for site,y in own.items()}
    all_y=np.array([r['y'] for r in fit])
    return fitted,climate,boundaries,float(all_y.mean()),float(np.quantile(all_y,0.90))


def predict(rows,parameters):
    fitted,climate,boundaries,overall,overall_q=parameters
    arrays={m:model.predict([features(r,m) for r in rows]) for m,model in fitted.items()}
    output=[]
    for j,row in enumerate(rows):
        y={k:v for k,v in row.items() if k not in ('history','following')}
        site=row['site']
        y.update(climatology=climate.get(site,overall),persistence=row['history'][0],
                 alert_threshold=boundaries.get(site,overall_q),alternate_hour_y=row['following'])
        for method,values in arrays.items():
            y[method]=float(values[j])+(row['mos'] if method=='mos_residual' else 0.)
        output.append(y)
    return output


def calibrate(rows):
    target=np.asarray([r['y'] for r in rows])
    return {m:np.sort(target-np.asarray([r[m] for r in rows])) for m in METHODS}


def add_uncertainty(rows,residual):
    for row in rows:
        for method,e in residual.items():
            lo,hi=np.quantile(e,[0.05,0.95])
            count=len(e)-int(np.searchsorted(e,row['alert_threshold']-row[method],side='left'))
            row[method+'_lo']=row[method]+float(lo)
            row[method+'_hi']=row[method]+float(hi)
            row[method+'_prob']=(count+1)/(len(e)+2)


def metrics(rows,method):
    y=np.asarray([r['y'] for r in rows])
    p=np.asarray([r[method] for r in rows])
    c=np.asarray([r['climatology'] for r in rows])
    b=np.asarray([r[method+'_prob'] for r in rows])
    lower=np.asarray([r[method+'_lo'] for r in rows])
    upper=np.asarray([r[method+'_hi'] for r in rows])
    sites=np.array([r['site'] for r in rows])
    event=np.asarray([r['y']>=r['alert_threshold'] for r in rows])
    error=p-y
    within_y=y.copy()
    within_e=error.copy()
    for site in np.unique(sites):
        mask=sites==site
        within_y[mask]-=y[mask].mean()
        within_e[mask]-=error[mask].mean()
    mse=np.mean(error**2)
    var=np.mean((y-y.mean())**2)
    within_var=np.mean(within_y**2)
    mse_climate=np.mean((y-c)**2)
    coverage=(lower<=y)&(y<=upper)
    return dict(n=len(y),MAE=float(np.mean(abs(error))),RMSE=float(np.sqrt(mse)),bias=float(error.mean()),
                pooled_R2=float(1-mse/var) if var else None,
                temporal_anomaly_R2=float(1-np.mean(within_e**2)/within_var) if within_var else None,
                MSE_skill_vs_climatology=float(1-mse/mse_climate) if mse_climate else None,
                AP=float(average_precision_score(event,b)) if event.any() and not event.all() else None,
                Brier=float(np.mean((b-event)**2)),events=int(event.sum()),
                event_peak_bias=float(error[event].mean()) if event.any() else None,
                interval_90_coverage=float(coverage.mean()),interval_90_mean_width=float(np.mean(upper-lower)),
                event_interval_90_coverage=float(coverage[event].mean()) if event.any() else None)


def error_tensor(rows,days,sites,methods):
    index={day:i for i,day in enumerate(days)}
    si={site:i for i,site in enumerate(sites)}
    errors=np.zeros((len(days),len(sites),len(methods)))
    mask=np.zeros((len(days),len(sites)))
    for row in rows:
        loc=index[row['issue']],si[row['site']]
        if mask[loc]:
            raise ValueError('Duplicate prediction on temporal panel')
        mask[loc]=1
        errors[loc]=[(row[m]-row['y'])**2 for m in methods]
    return errors,mask


def joint_bootstrap(panels,plan,block):
    lead_list=plan['leads_hours']
    sites=plan['groups']['south']+plan['groups']['north']
    contrasts=[tuple(x) for x in plan['contrasts']]
    methods=list(dict.fromkeys(m for pair in contrasts for m in pair))
    ids=np.array([(methods.index(a),methods.index(b)) for a,b in contrasts])
    draws=plan['bootstrap']['draws']
    rng=np.random.default_rng(plan['bootstrap']['seed']+block)
    accum=[]
    centers=[]
    for fold in FOLDS:
        start,end=map(datetime.fromisoformat,plan['dates'][fold])
        calendar=[(start+delta*DAY).date().isoformat() for delta in range((end-start).days+1)]
        core=[error_tensor(panels[fold,lead],calendar,sites,methods) for lead in lead_list]
        error=np.stack([x[0] for x in core],axis=1)
        valid=np.stack([x[1] for x in core],axis=1)
        points=(error.sum(axis=0)/valid.sum(axis=0)[...,None]).mean(axis=1)
        centers.append((1-points[:,ids[:,0]]/points[:,ids[:,1]]).ravel())
        count=len(calendar)
        simulations=np.empty((draws,len(lead_list)*len(contrasts)))
        for first in range(0,draws,1000):
            n=min(1000,draws-first)
            starts=rng.integers(0,count,(n,(count+block-1)//block,1))
            indices=((starts+np.arange(block))%count).reshape(n,-1)[:,:count]
            weights=np.zeros((n,count))
            np.add.at(weights,(np.arange(n)[:,None],indices),1)
            w=weights@valid.reshape(count,-1)
            sums=(weights@error.reshape(count,-1)).reshape(n,len(lead_list),len(sites),len(methods))
            if not np.all(w>0):
                raise ValueError('A temporal block draw lacks matched evidence for a site')
            mse=(sums/w.reshape(n,len(lead_list),len(sites),1)).mean(axis=2)
            simulations[first:first+n]=(1-mse[:,:,ids[:,0]]/mse[:,:,ids[:,1]]).reshape(n,-1)
        accum.append(simulations)
    sampled=np.concatenate(accum,axis=1)
    point=np.concatenate(centers)
    stderr=sampled.std(axis=0,ddof=1)
    z=np.divide(sampled-point,stderr,where=stderr>0,out=np.zeros_like(sampled))
    critical=np.quantile(np.max(np.abs(z),axis=1),0.95)
    out=[]
    for i,(fold,h,(candidate,control)) in enumerate(
        (f,h,pair) for f in FOLDS for h in lead_list for pair in contrasts
    ):
        out.append(dict(fold=fold,lead_hours=h,candidate=candidate,control=control,block_days=block,draws=draws,
                        MSE_skill=point[i],simultaneous_low=point[i]-critical*stderr[i],
                        simultaneous_high=point[i]+critical*stderr[i]))
    return out


def reliability_bins(rows,method):
    bins=(0.,0.10,0.30,0.50,0.70,1.01)
    results=[]
    for a,b in zip(bins,bins[1:]):
        sub=[r for r in rows if a<=r[method+'_prob']<b]
        if sub:
            results.append(dict(method=method,bin_start=a,bin_end=min(1,b),n=len(sub),
                                mean_probability=float(np.mean([r[method+'_prob'] for r in sub])),
                                observed_rate=float(np.mean([r['y']>=r['alert_threshold'] for r in sub]))))
    return results


def write_predictions(path,rows):
    with gzip.open(path,'wt',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    started=perf_counter()
    plan,seal=sealed_scope(PROTOCOL)
    pre_scope,pre_pin=sealed_scope(PREFLIGHT)
    for p,h in plan['preflight_hashes'].items():
        if digest(OUT/p)!=h:
            raise ValueError('Prerequisite benchmark evidence differs')
    preflight=json.loads((OUT/'V78_FINAL_MATCHED_PREFLIGHT.json').read_bytes())
    if preflight['pass_all'] is not True or not plan['holdouts_protected']:
        raise ValueError('Chronological matched preflight has not passed')
    proof=OUT/'V78_BENCHMARK_EXECUTION.json'
    if proof.exists():
        raise FileExistsError('Verified result already exists')
    data=dataset(plan,pre_scope,pre_pin)
    folds=list(FOLDS)
    groups=plan['groups']
    predictions={}
    rows=[]
    all_predictions=[]
    reliability=[]
    calibration_counts={}
    with threadpool_limits(limits=2):
        for lead in plan['leads_hours']:
            for fit_group in ('all','north','south'):
                is_in=lambda r:fit_group=='all' or r['site'] in groups[fit_group]
                fitted=predictors([r for r in data['fit',lead] if is_in(r)],plan['ridge_alpha'])
                cal=predict([r for r in data['calibration',lead] if is_in(r)],fitted)
                residual=calibrate(cal)
                calibration_counts[f'{lead}_{fit_group}']=len(cal)
                for fold in folds:
                    validate=[r for r in data[fold,lead] if fit_group=='all' or not is_in(r)]
                    panel=predict(validate,fitted)
                    add_uncertainty(panel,residual)
                    output_group='all' if fit_group=='all' else ('north' if fit_group=='south' else 'south')
                    if fit_group=='all':
                        predictions[fold,lead]=panel
                    for row in panel:
                        all_predictions.append(dict(fold=fold,fit_group=fit_group,**row))
                    scopes={output_group:panel}
                    if fit_group=='all':
                        for zone,stations in groups.items():
                            scopes[zone]=[r for r in panel if r['site'] in stations]
                        for site in groups['north']+groups['south']:
                            scopes[site]=[r for r in panel if r['site']==site]
                    for label,subset in scopes.items():
                        for m in METHODS:
                            rows.append(dict(fold=fold,lead_hours=lead,fit_group=fit_group,group=label,
                                             method=m,**metrics(subset,m)))
                            if label==output_group:
                                reliability.extend(dict(fold=fold,lead_hours=lead,fit_group=fit_group,group=label,**x)
                                                   for x in reliability_bins(subset,m))
        bootstrap=[]
        for block in plan['bootstrap']['block_days']:
            bootstrap.extend(joint_bootstrap(predictions,plan,block))
    sensitivity=[]
    for (fold,lead),panel in predictions.items():
        common=[r for r in panel if isfinite(r['alternate_hour_y'])]
        for alignment,key in [('preceding','y'),('following','alternate_hour_y')]:
            scores={m:float(np.mean([(r[m]-r[key])**2 for r in common])) for m in ('raw','mos')}
            sensitivity.append(dict(fold=fold,lead_hours=lead,aligned_hour=alignment,n=len(common),
                                    MOS_skill_vs_raw=1-scores['mos']/scores['raw']))
    write_csv(OUT/'V78_BENCHMARK_RESULTS.csv',rows)
    write_csv(OUT/'V78_BENCHMARK_UNCERTAINTY.csv',bootstrap)
    write_csv(OUT/'V78_EVENT_RELIABILITY.csv',reliability)
    write_csv(OUT/'V78_CLOCK_SENSITIVITY.csv',sensitivity)
    write_predictions(OUT/'V78_MATCHED_PREDICTIONS.csv.gz',all_predictions)
    results=dict(protocol_sha256=seal,fit_done=True,rows=len(rows),matched_primary=sum(len(r) for r in predictions.values()),
                 prediction_rows=len(all_predictions),uncertainty_rows=len(bootstrap),reliability_rows=len(reliability),
                 calibration_count=calibration_counts,cpu_wall_seconds=perf_counter()-started,no_operational_claim=True)
    atomically(proof,results)
    print(json.dumps(results))


if __name__=='__main__':
    run()
