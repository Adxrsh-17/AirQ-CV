"""Reconcile the exposed PM2.5 tail finding and screen fresh date support."""

from collections import Counter, defaultdict
import csv
from datetime import UTC, datetime, timedelta
import gzip
import json
from statistics import mean

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from .contract import ROOT, digest
from .v76_ads import atomically, sealed_scope
from .v78_roster import write_csv
from .v79_acquire import OUT as V79
from .v79_preflight import paths_for
from .v80_acquire import OUT

PROTOCOL=OUT/'V80_TAIL_AND_EXPANSION_PROTOCOL.json'
FOLDS=('spring','autumn')
METHODS=('raw','mos','regional_ridge','equal_mix')
CONTRASTS=('prediction_bias_difference','peak_absolute_error_difference','peak_squared_error_difference',
           'event_coverage_difference')
HOUR=timedelta(hours=1)


def fresh_coverage(plan):
    fresh,_=sealed_scope(PROTOCOL)
    if fresh['fresh_coverage']['model_fitting_authorized_by_this_protocol']:
        raise ValueError('Unexpected fresh-date scope')
    start=datetime(2026,1,1,tzinfo=UTC)
    end=datetime(2026,11,1,tzinfo=UTC)
    windows=defaultdict(dict)
    outcome=[]
    for site,path in paths_for(plan).items():
        names=['Samplingpoint','Pollutant','Unit','AggType','Start','End','Validity','Verification','Value']
        table=pq.read_table(path,columns=names,filters=[('End','>=',start.replace(tzinfo=None)-3*timedelta(days=1)),
                                                       ('End','<',end.replace(tzinfo=None)+HOUR)])
        present=table['Value'].is_valid().to_pylist()
        clocks=set()
        for row,valid in zip(table.drop(['Value']).to_pylist(),present,strict=True):
            if row['Samplingpoint']!=f'FR/SPO-{site}_6001' or row['Unit']!='ug.m-3' or row['Pollutant']!=6001:
                raise ValueError('PM2.5 coverage metadata has unexpected station or species')
            a,b=row['Start'],row['End']
            if (valid and row['Validity']==row['Verification']==1 and row['AggType']=='hour'
                    and b-a==HOUR and b.minute==b.second==0):
                if a.tzinfo is None and b.tzinfo is None:
                    b=(b-HOUR).replace(tzinfo=UTC)
                else:
                    if a.tzinfo is None or b.tzinfo is None:
                        raise ValueError('Mixed archive time metadata')
                    b=b.astimezone(UTC)
                clocks.add(b)
        zone=next(z for z,sites in plan['groups'].items() if site in sites)
        dates={start+timedelta(days=i) for i in range((end-start).days)}
        supported={d for d in dates if all(d+HOUR*h in clocks for h in (15,6,5,3,-18,-66))}
        windows[zone][site]=supported
        month_t=Counter(d.month for d in dates if d+15*HOUR in clocks)
        month_s=Counter(d.month for d in supported)
        for m in range(1,11):
            outcome.append(dict(site=site,zone=zone,month=f'2026-{m:02}',verified_15utc_days=month_t[m],
                                with_all_preissue_history_days=month_s[m],payload_sha256=digest(path)))
    days=sorted({d for group in windows.values() for x in group.values() for d in x})
    common=[d for d in days if all(sum(d in x for x in group.values())>=2 for group in windows.values())]
    seasonal={label:sum(d.month in months for d in common)
              for label,months in (('january_april',range(1,5)),('july_october',range(7,11)))}
    return outcome,dict(days_two_or_more_sites_per_zone=len(common),month_common_counts=dict(Counter(d.month for d in common)),
                        latest_verified_15utc_support=max((r['month'] for r in outcome if r['verified_15utc_days']),default=None),
                        seasonal_origin_counts=seasonal,minimum_two_60_origin_seasons_pass=all(n>=60 for n in seasonal.values()),
                        looked_at_concentrations=False,
                        forecast_target_support_verified=False,coverage_clocks_are_not_delivery_evidence=True)


def tail(row,method):
    y=float(row['y']); p=float(row[method]); prob=float(row[method+'_prob'])
    coverage=float(row[method+'_lo'])<=y<=float(row[method+'_hi'])
    return p-y,prob,coverage


def describe(panel,fold,threshold):
    event=[r for r in panel if float(r['y'])>=float(r['pm_threshold'])]
    control=[r for r in panel if float(r['y'])<float(r['pm_threshold'])]
    diagnostics=[]
    for m in METHODS:
        metrics=[tail(r,m) for r in event]
        fp=sum(tail(r,m)[1]>=threshold for r in control)
        tp=sum(prob>=threshold for _,prob,_ in metrics)
        diagnostics.append(dict(fold=fold,method=m,pairs=len(panel),high_cases=len(event),
                                high_date_origins=len({r['issue'] for r in event}),bias=mean(e for e,_,_ in metrics),
                                mean_absolute_error=mean(abs(e) for e,_,_ in metrics),
                                interval_coverage=mean(cover for _,_,cover in metrics),
                                under_interval=sum(float(r['y'])<float(r[m+'_lo']) for r in event),
                                over_interval=sum(float(r['y'])>float(r[m+'_hi']) for r in event),
                                warnings_tp=tp,warnings_fp=fp,false_alarm_rate=fp/len(control),
                                precision=tp/(tp+fp) if tp+fp else None))
    site=[]
    for label in ('all','wet','dry','north','south'):
        rows=[r for r in event if label in ('all',r['zone'],r['era5_diagnostic'])]
        if not rows:
            continue
        raw=mean((float(r['raw'])-float(r['mos']))/3 for r in rows)
        history=mean((float(r['regional_ridge'])-float(r['mos']))/3 for r in rows)
        difference=mean(float(r['equal_mix'])-float(r['mos']) for r in rows)
        if not np.isclose(raw+history,difference):
            raise ValueError('Saved equal-blend decomposition failed')
        site.append(dict(fold=fold,stratum=label,event_cases=len(rows),event_dates=len({r['issue'] for r in rows}),
                         equal_minus_mos=difference,raw_component=raw,history_component=history))
    return diagnostics,site


def daily_event_array(panel,calendar):
    byday={d:i for i,d in enumerate(calendar)}
    result=np.zeros((len(calendar),5))
    for r in panel:
        if float(r['y'])<float(r['pm_threshold']):
            continue
        a,_,ac=tail(r,'equal_mix')
        b,_,bc=tail(r,'mos')
        result[byday[r['issue']]]+=np.asarray([1,a-b,abs(a)-abs(b),a*a-b*b,int(ac)-int(bc)])
    return result


def block_family(panels,dates,draws,block,seed):
    rng=np.random.default_rng(seed+block)
    estimates=[]
    samples=[]
    for fold in FOLDS:
        a,b=map(datetime.fromisoformat,dates[fold])
        n=(b-a).days+1
        calendar=[(a+timedelta(days=i)).date().isoformat() for i in range(n)]
        daily=daily_event_array(panels[fold],calendar)
        base=daily.sum(axis=0)
        estimates.extend(base[1:]/base[0])
        simulation=[]
        for offset in range(0,draws,1000):
            batch=min(draws-offset,1000)
            starts=rng.integers(0,n,(batch,(n+block-1)//block,1))
            mapped=((starts+np.arange(block))%n).reshape(batch,-1)[:,:n]
            weights=np.zeros((batch,n))
            np.add.at(weights,(np.arange(batch)[:,None],mapped),1)
            summed=weights@daily
            if np.any(summed[:,0]==0):
                raise ValueError('Event block draws lack event support')
            simulation.append(summed[:,1:]/summed[:,[0]])
        samples.append(np.concatenate(simulation))
    point=np.asarray(estimates)
    replicated=np.concatenate(samples,axis=1)
    sigma=replicated.std(axis=0,ddof=1)
    standardized=np.divide(replicated-point,sigma,out=np.zeros_like(replicated),where=sigma>0)
    critical=np.quantile(np.max(abs(standardized),axis=1),.95)
    return [dict(fold=f,contrast=c,block_days=block,draws=draws,estimate=float(p),
                 simultaneous_lo=float(p-critical*s),simultaneous_hi=float(p+critical*s))
            for (f,c),p,s in zip(((x,y) for x in FOLDS for y in CONTRASTS),point,sigma,strict=True)]


def run():
    config,pin=sealed_scope(PROTOCOL)
    plan,_=sealed_scope(V79/'V79_COMPETITIVE_BENCHMARK_PROTOCOL.json')
    registry=json.loads((ROOT/'V3A_EXPERIMENT_REGISTRY.json').read_bytes())
    predecessor=registry['v7_9_fresh_competitive_regime_fusion']['artifacts_sha256']
    path=V79/'V79_MATCHED_PREDICTIONS.csv.gz'
    if digest(path)!=predecessor[path.relative_to(ROOT).as_posix()]:
        raise ValueError('V7.9 saved forecasts fail integrity check')
    with gzip.open(path,'rt',newline='',encoding='utf-8') as stream:
        rows=[r for r in csv.DictReader(stream) if r['fit_zone']=='all']
    panels={fold:[r for r in rows if r['fold']==fold] for fold in FOLDS}
    tail_rows=[]
    shifts=[]
    for fold,values in panels.items():
        report,parts=describe(values,fold,config['tail_diagnostic']['diagnostic_probability_threshold'])
        tail_rows.extend(report)
        shifts.extend(parts)
    write_csv(OUT/'V80_V79_HIGH_EPISODE_AUDIT.csv',tail_rows)
    write_csv(OUT/'V80_V79_PEAK_BIAS_DECOMPOSITION.csv',shifts)
    uncertainty=[]
    controls=config['tail_diagnostic']['dependence']
    with threadpool_limits(limits=2):
        for block in controls['block_days']:
            uncertainty.extend(block_family(panels,plan['dates'],controls['draws'],block,controls['seed']))
    write_csv(OUT/'V80_V79_TAIL_UNCERTAINTY.csv',uncertainty)
    support,summary=fresh_coverage(plan)
    write_csv(OUT/'V80_FRESH_PM25_COVERAGE.csv',support)
    result=dict(protocol_sha256=pin,source_predictions_sha256=digest(path),prior_matched_predictions=len(rows),
                uncertainty_rows=len(uncertainty),fresh_coverage=summary,fit_executed=False)
    atomically(OUT/'V80_TAIL_EXECUTION.json',result)
    print(json.dumps(result))


if __name__=='__main__':
    run()
