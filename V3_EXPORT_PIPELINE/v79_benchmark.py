"""Run the frozen V7.9 benchmark and preserve matched evidence."""

from collections import defaultdict
import csv
from datetime import UTC, datetime, timedelta
import gzip
import json
from math import isfinite
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from .contract import digest
from .v76_ads import atomically, sealed_scope
from .v77_french_benchmark import read_forecasts
from .v78_benchmark import joint_bootstrap
from .v79_acquire import OUT, PREFLIGHT
from .v79_fusion import CANDIDATES, METHODS, apply_calibration, calibration, fit_weights, predict, train
from .v79_preflight import date_groups, files, paths_for
from .v79_weather import wet_diagnostic
from .v78_benchmark import load_observations
from .v78_roster import HOUR, write_csv

PROTOCOL=OUT/'V79_COMPETITIVE_BENCHMARK_PROTOCOL.json'
FOLDS=('spring','autumn')
CONTENTION=('raw','mos','persistence','history_ridge','regional_ridge')
LAGS=(6,5,3,-18,-66)


def history_at(values,day,delay=3):
    if delay<3:
        raise ValueError('History cannot pass its nominal cutoff')
    offset=delay-3
    x=tuple(values.get(day+(h-offset)*HOUR,np.nan) for h in LAGS)
    return x if all(map(isfinite,x)) else None


def matched_data(plan,scope,pin):
    windows={}
    for phase,v in scope['dates'].items():
        for j,period in enumerate(v if isinstance(v[0],list) else [v]):
            windows[f'{phase}_{j}']=period
    obs={site:load_observations(path,site,windows) for site,path in paths_for(plan).items()}
    point={}
    for file,cycles in files(scope,pin):
        p,_=read_forecasts(file,cycles,plan['coords_deg'],plan['coords_deg'])
        for key,reading in p.items():
            if key[2]==15:
                if key in point:
                    raise ValueError('Overlap between acquired successor and cached forecast archive')
                point[key]=reading
    prereg={}
    with (OUT/'V79_COVERAGE_PREFLIGHT.csv').open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            prereg[row['phase'],row['site']]=int(row['full_match'])
    z={s:g for g,sites in plan['groups'].items() for s in sites}
    phase_data={}
    past={}
    for phase,days in date_groups(scope).items():
        paired=[]
        stale=[]
        for clock in sorted(days):
            start=datetime.fromisoformat(clock).replace(tzinfo=UTC)
            eligible={s:history_at(obs[s],start) for s in z}
            delayed={s:history_at(obs[s],start,6) for s in z}
            for site,latest in eligible.items():
                if latest is None:
                    continue
                raw=point.get((clock,site,15,'raw'),np.nan)
                mos=point.get((clock,site,15,'mos'),np.nan)
                y=obs[site].get(start+15*HOUR,np.nan)
                if not all(map(isfinite,(raw,mos,y))):
                    continue
                peers=[v[0] for s,v in eligible.items() if v is not None and s!=site and z[s]==z[site]]
                row=dict(phase=phase,issue=clock,site=site,zone=z[site],lead=6,y=y,raw=raw,mos=mos,history=latest,
                         peer=float(np.median(peers)) if peers else latest[0],age=3,
                         alternate=obs[site].get(start+16*HOUR,np.nan))
                paired.append(row)
                if delayed[site] is not None:
                    previous_peers=[v[0] for s,v in delayed.items() if v is not None and s!=site and z[s]==z[site]]
                    stale.append(dict(row,history=delayed[site],age=6,
                                      peer=float(np.median(previous_peers)) if previous_peers else delayed[site][0]))
        if any(sum(row['site']==s for row in paired)!=prereg[phase,s] for s in z):
            raise ValueError('Independent availability count differs from numerical complete cases')
        phase_data[phase]=paired
        past[phase]=stale
    return phase_data,past


def evaluate(rows,method):
    actual=np.array([r['y'] for r in rows])
    forecast=np.array([r[method] for r in rows])
    event=np.array([r['y']>=r['pm_threshold'] for r in rows])
    error=forecast-actual
    sites=np.array([r['site'] for r in rows])
    anomaly_y=actual.copy()
    anomaly_error=error.copy()
    for site in set(sites):
        group=sites==site
        anomaly_y[group]-=actual[group].mean()
        anomaly_error[group]-=error[group].mean()
    yvar=np.mean((actual-actual.mean())**2)
    avar=np.mean(anomaly_y**2)
    mse=float(np.mean(error**2))
    probability=np.array([r[method+'_prob'] for r in rows])
    lo=np.array([r[method+'_lo'] for r in rows])
    hi=np.array([r[method+'_hi'] for r in rows])
    p90=np.array([r[method+'_p90'] for r in rows])
    score=actual-p90
    coverage=(lo<=actual)&(hi>=actual)
    interval=hi-lo+20*(np.maximum(lo-actual,0)+np.maximum(actual-hi,0))
    raw_mse=np.mean([(r['raw']-r['y'])**2 for r in rows])
    mos_mse=np.mean([(r['mos']-r['y'])**2 for r in rows])
    return dict(n=len(rows),origins=len({r['issue'] for r in rows}),MAE=float(np.mean(abs(error))),
                RMSE=float(np.sqrt(mse)),bias=float(error.mean()),R2=float(1-mse/yvar) if yvar>0 else None,
                temporal_anomaly_R2=float(1-np.mean(anomaly_error**2)/avar) if avar>0 else None,
                skill_raw=1-mse/raw_mse if raw_mse>0 else None,skill_mos=1-mse/mos_mse if mos_mse>0 else None,
                events=int(event.sum()),event_origins=len({r['issue'] for r,yes in zip(rows,event,strict=True) if yes}),
                peak_bias=float(error[event].mean()) if event.any() else None,
                peak_MAE=float(np.mean(abs(error[event]))) if event.any() else None,
                event_AP=float(average_precision_score(event,probability)) if event.any() and not event.all() else None,
                Brier=float(np.mean((probability-event)**2)),q90_pinball=float(np.mean(np.maximum(.9*score,-.1*score))),
                CRPS=float(np.mean([r[method+'_crps'] for r in rows])),
                interval_90_coverage=float(np.mean(coverage)),interval_width=float(np.mean(hi-lo)),
                pooled_residual_coverage=float(np.mean([r[method+'_pool_coverage'] for r in rows])),
                interval_score=float(interval.mean()),
                peak_coverage=float(np.mean(coverage[event])) if event.any() else None)


def evaluate_subgroups(fold,rows):
    strata={'all':rows}
    for zone in ('south','north'):
        strata[zone]=[r for r in rows if r['zone']==zone]
    for site in sorted({r['site'] for r in rows}):
        strata[site]=[r for r in rows if r['site']==site]
    for name in ('dry','wet'):
        strata[name]=[r for r in rows if r['era5_diagnostic']==name]
    return [dict(fold=fold,group=label,method=m,**evaluate(pieces,m))
            for label,pieces in strata.items() if pieces for m in METHODS]


def reliability(fold,rows):
    output=[]
    for m in METHODS:
        for lo,hi in zip((0.,.1,.3,.5,.7),(0.1,.3,.5,.7,1.01),strict=True):
            records=[r for r in rows if lo<=r[m+'_prob']<hi]
            if records:
                output.append(dict(fold=fold,method=m,bin_lower=lo,bin_upper=min(hi,1),n=len(records),
                                   mean_probability=float(np.mean([r[m+'_prob'] for r in records])),
                                   event_fraction=float(np.mean([r['y']>=r['pm_threshold'] for r in records]))))
    return output


def put_rain(rows,rain):
    for r in rows:
        precip=rain.get((r['site'],r['issue']))
        r['era5_rain_09_15_mm']=precip
        r['era5_diagnostic']='unavailable' if precip is None else (
            'wet' if precip>=1 else 'dry' if precip<=0.1 else 'intermediate')


def write_predictions(path,rows):
    with gzip.open(path,'wt',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    start=perf_counter()
    plan,seal=sealed_scope(PROTOCOL)
    scope,pin=sealed_scope(PREFLIGHT)
    for evidence,want in plan['preflight_sha256'].items():
        if (OUT/evidence).parent!=OUT or digest(OUT/evidence)!=want:
            raise ValueError('Scientific preflight differs')
    if plan['qualification']!='PASS_ARCHIVED_DEVELOPMENT' or plan['acquisition_scope_sha256']!=pin:
        raise ValueError('Benchmark is not authorized by its coverage gate')
    if (OUT/'V79_EXECUTION.json').exists():
        raise FileExistsError('Measured execution already exists')
    data,stale=matched_data(plan,scope,pin)
    rain=wet_diagnostic(plan)
    primary={}
    metrics=[]
    geo=[]
    calibration_rows=[]
    late=[]
    alternate=[]
    combined=[]
    parameters={}
    with threadpool_limits(limits=2):
        for pg in ('all','north','south'):
            keep=lambda r:pg=='all' or r['zone']==pg
            m=train([r for r in data['fit'] if keep(r)])
            fit_weights(m,[r for r in data['select'] if keep(r)])
            bank=calibration(predict(m,[r for r in data['calibrate'] if keep(r)]))
            parameters[pg]=dict(convex=m.blend.tolist(),robust=m.robust.tolist(),
                                low_high_disagreement_weights=[z.tolist() for z in m.branches],
                                disagreement_threshold=float(m.split),high_prediction_threshold=float(m.upper_split))
            for fold in FOLDS:
                panel=predict(m,[r for r in data[fold] if pg=='all' or not keep(r)])
                apply_calibration(panel,bank)
                put_rain(panel,rain)
                if pg=='all':
                    primary[fold]=panel
                    metrics.extend(evaluate_subgroups(fold,panel))
                    calibration_rows.extend(reliability(fold,panel))
                    delayed=predict(m,stale[fold])
                    index={(r['site'],r['issue']) for r in delayed}
                    other=[r for r in panel if (r['site'],r['issue']) in index]
                    for age,items in [(3,other),(6,delayed)]:
                        for name in METHODS:
                            late.append(dict(fold=fold,age_assumption_hours=age,method=name,n=len(items),
                                             RMSE=float(np.sqrt(np.mean([(r[name]-r['y'])**2 for r in items])))))
                    aligned=[r for r in panel if isfinite(r['alternate'])]
                    for a,key in [('preceding','y'),('following','alternate')]:
                        scores={name:np.mean([(r[name]-r[key])**2 for r in aligned]) for name in METHODS}
                        for name in CANDIDATES:
                            alternate.append(dict(fold=fold,window=a,method=name,n=len(aligned),
                                                  skill_raw=float(1-scores[name]/scores['raw']),
                                                  skill_mos=float(1-scores[name]/scores['mos'])))
                else:
                    geo.extend(dict(fold=fold,fit_zone=pg,test_zone=panel[0]['zone'],method=name,**evaluate(panel,name))
                               for name in METHODS)
                combined.extend(dict(fold=fold,fit_zone=pg,**r) for r in panel)
        boot=dict(leads_hours=[6],groups=plan['groups'],dates=plan['dates'],contrasts=plan['contrasts'],
                  bootstrap=plan['bootstrap'])
        uncertainty=[]
        # Reuse the V7.8 implementation with V7.8 fold keys internally, preserving the new schedules.
        boot['dates']={**boot['dates'],'winter':plan['dates']['spring'],'summer':plan['dates']['autumn']}
        fit={('winter',6):primary['spring'],('summer',6):primary['autumn']}
        for block in plan['bootstrap']['block_days']:
            for row in joint_bootstrap(fit,boot,block):
                row['fold']='spring' if row['fold']=='winter' else 'autumn'
                uncertainty.append(row)
    for name,table in (('REGIME_FUSION_RESULTS',metrics),('GEOGRAPHIC_GENERALIZATION',geo),('PAIRED_UNCERTAINTY',uncertainty),
                      ('EVENT_RELIABILITY',calibration_rows),('CONDITIONAL_AGE_SENSITIVITY',late),('WINDOW_SENSITIVITY',alternate)):
        write_csv(OUT/f'V79_{name}.csv',table)
    write_predictions(OUT/'V79_MATCHED_PREDICTIONS.csv.gz',combined)
    atomically(OUT/'V79_FUSION_PARAMETERS.json',parameters)
    proof=dict(protocol_sha256=seal,counts={f:{'pairs':len(r),'origins':len({x['issue'] for x in r}),
               'wet_pairs':sum(x['era5_diagnostic']=='wet' for x in r),'dry_pairs':sum(x['era5_diagnostic']=='dry' for x in r),
               'wet_origins':len({x['issue'] for x in r if x['era5_diagnostic']=='wet'}),
               'dry_origins':len({x['issue'] for x in r if x['era5_diagnostic']=='dry'}),
               'high_origins':len({x['issue'] for x in r if x['y']>=x['pm_threshold']})}
               for f,r in primary.items()},fit_counts={f:len(data[f]) for f in ('fit','select','calibrate')},
               metrics_rows=len(metrics),prediction_rows=len(combined),interval_rows=len(uncertainty),
               wall_seconds=perf_counter()-start,operational_availability_verified=False)
    atomically(OUT/'V79_EXECUTION.json',proof)
    print(json.dumps(proof))


if __name__=='__main__':
    run()
