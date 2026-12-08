"""Score the gated French historical panel without an operational availability claim."""

from collections import defaultdict
import csv
from datetime import UTC, datetime, timedelta
from io import TextIOWrapper
import json
from math import cos, hypot, isfinite, pi
import re
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import average_precision_score

from .contract import digest
from .v76_ads import atomically, sealed_scope
from .v76_qualification import active_position, HOUR
from .v77_cams import OUT, private
from .v77_france_acquire import PLAN, dates, schedule, vetted_receipt
from .v77_french_targets import data_inventory

MEMBER=re.compile(r'(raw|mos)_D([01])_PM25_hourly_(\d{4}-\d{2}-\d{2})_FR\.csv')


def read_forecasts(path,cycles,stations,coords):
    locations=defaultdict(list)
    admitted={}
    members=set()
    with ZipFile(path) as archive:
        entries=archive.infolist()
        if len(entries)>4*len(cycles)+1 or sum(e.file_size for e in entries)>110_000_000:
            raise ValueError('Size or member count outside expected forecast archive bounds')
        for item in entries:
            result=MEMBER.fullmatch(item.filename)
            with archive.open(item) as file:
                rows=csv.DictReader(TextIOWrapper(file,encoding='utf-8-sig'),delimiter=';')
                if not result:
                    if not re.fullmatch(r'station_list_\d{8}\.csv',item.filename) or locations:
                        raise ValueError('Unexpected ZIP member')
                    for row in rows:
                        if row['id'] in stations:
                            locations[row['id']].append(row)
                    continue
                method,band,cycle=result.groups()
                group=(method,band,cycle)
                if cycle not in cycles or group in members:
                    raise ValueError('Out-of-scope forecast file or duplicate')
                members.add(group)
                start=datetime.fromisoformat(cycle).replace(tzinfo=UTC)
                for row in rows:
                    site=row['station_id']
                    if site not in stations:
                        continue
                    lead = int(row['lead_time_hour'])
                    clock = datetime.fromisoformat(row['datetime'])
                    if (clock.tzinfo is not None or clock.replace(tzinfo=UTC)!=start+lead*HOUR
                            or lead//24!=int(band) or row['species']!='PM2.5'):
                        raise ValueError('CAMS site forecast chemistry, lead or valid-time mismatch')
                    key=(cycle,site,lead,method)
                    if key in admitted:
                        raise ValueError('Duplicate cohort forecast')
                    value=row[f'conc_{method}_micrograms_per_m3']
                    admitted[key]=float(value) if value else np.nan
    for cycle,site,lead,_ in admitted:
        valid=(datetime.fromisoformat(cycle)+lead*HOUR).date()
        position=active_position(locations[site],valid)
        if not position:
            raise ValueError('Missing effective CAMS location for a reported forecast')
        lat, lon = coords[site]
        distance=hypot(111_195*(lat-float(position['lat'])),
                       111_195*cos(lat*pi/180)*(lon-float(position['lon'])))
        if distance>150:
            raise ValueError('Forecast and verified target sites are geographically non-equivalent')
    if set(locations)!=set(stations):
        raise ValueError('Missing cohort station position metadata')
    return admitted,dict(requested_cycles=len(cycles),forecast_members=len(members),requested_members=4*len(cycles))


def station_block(panel,method,indices=None):
    y=panel['target']
    if indices is not None:
        y=y[indices]
        prediction=panel[method][indices]
    else:
        prediction=panel[method]
    e=prediction-y
    return np.nanmean(e**2,axis=-3)


def paired_skill(panel,indices=None):
    a=station_block(panel,'raw',indices).mean(axis=-1)
    b=station_block(panel,'mos',indices).mean(axis=-1)
    with np.errstate(invalid='ignore',divide='ignore'):
        return 1-b/a


def interval_family(panels, draws, block, seed):
    random=np.random.default_rng(seed+block)
    point=np.concatenate([paired_skill(panel) for panel in panels])
    paired=np.empty((draws,len(point)))
    for lo in range(0,draws,1000):
        n=min(1000,draws-lo)
        sims=[]
        for panel in panels:
            size,_,_=panel['target'].shape
            starts=random.integers(0,size,(n,(size+block-1)//block,1))
            chunks=(starts+np.arange(block))%size
            indices=chunks.reshape(n,-1)[:,:size]
            sims.append(paired_skill(panel,indices))
        paired[lo:lo+n]=np.concatenate(sims,axis=1)
    if not np.isfinite(paired).all():
        raise ValueError('Temporal-block uncertainty invalid for available station support')
    scale=paired.std(axis=0,ddof=1)
    delta=np.divide(paired-point,scale,out=np.zeros_like(paired),where=scale>0)
    critical=np.quantile(np.abs(delta).max(axis=1),0.95)
    return point,point-critical*scale,point+critical*scale


def array_panel(day_list,sites,leads,history,point,source_hour,delta=0):
    shape=(len(day_list),len(leads),len(sites))
    table={method:np.full(shape,np.nan) for method in ('target','raw','mos','persistence')}
    for i,day in enumerate(day_list):
        origin=datetime.fromisoformat(day).replace(tzinfo=UTC)+source_hour*HOUR
        for j,lead in enumerate(leads):
            for k,site in enumerate(sites):
                valid=origin+lead*HOUR
                target=history[site].get(valid+delta*HOUR,np.nan)
                raw=point.get((day,site,source_hour+lead,'raw'),np.nan)
                mos=point.get((day,site,source_hour+lead,'mos'),np.nan)
                if not (isfinite(target) and isfinite(raw) and isfinite(mos)):
                    continue
                slot=(i,j,k)
                table['target'][slot]=target
                table['raw'][slot]=raw
                table['mos'][slot]=mos
                table['persistence'][slot]=history[site].get(valid-timedelta(days=1),np.nan)
    return table


def climatology(train,sites,leads,windows,origin_hour):
    normals, extremes=[],[]
    for lead in leads:
        climat, threshold=[],[]
        for site in sites:
            clocks=[datetime.fromisoformat(day).replace(tzinfo=UTC)+(origin_hour+lead)*HOUR for day in sorted(dates(windows))]
            values=[train[site][time] for time in clocks if time in train[site]]
            if len(values)<60:
                raise ValueError('Insufficient chronological training targets for climatology')
            climat.append(float(np.mean(values)))
            threshold.append(float(np.quantile(values,0.9)))
        normals.append(climat)
        extremes.append(threshold)
    return np.asarray(normals),np.asarray(extremes)


def error_rows(y,pred,reference,threshold):
    admitted=np.isfinite(y)&np.isfinite(pred)&np.isfinite(reference)
    if not admitted.any():
        return dict(cases=0)
    y,pred,clim,target_q=(x[admitted] for x in (y,pred,reference,threshold))
    e=pred-y
    anomaly_denom=float(np.sum((y-clim)**2))
    pooled_denom=float(np.sum((y-y.mean())**2))
    exceed=y>=target_q
    ap=average_precision_score(exceed,pred-target_q) if exceed.any() and not exceed.all() else None
    return dict(cases=len(y),MAE_ug_m3=float(np.mean(abs(e))),RMSE_ug_m3=float(np.sqrt(np.mean(e**2))),
                bias_ug_m3=float(e.mean()),pooled_R2=float(1-np.sum(e**2)/pooled_denom) if pooled_denom else None,
                anomaly_R2=float(1-np.sum(e**2)/anomaly_denom) if anomaly_denom else None,
                event_cases=int(exceed.sum()),event_average_precision_raw_rank=ap,
                peak_bias_ug_m3=float(e[exceed].mean()) if exceed.any() else None)


def results_for(fold,table,leads,groups,clim,threshold):
    rows=[]
    for lead,h in enumerate(leads):
        for group, indices in groups.items():
            y=table['target'][:,lead,indices]
            normal=np.broadcast_to(clim[lead,indices],y.shape)
            high=np.broadcast_to(threshold[lead,indices],y.shape)
            prior=table['persistence'][:,lead,indices]
            for matched in ('external_and_climatology','persistence_archival_sensitivity'):
                target=np.where(np.isfinite(prior),y,np.nan) if matched.startswith('persistence') else y
                methods={'raw':table['raw'][:,lead,indices],'mos':table['mos'][:,lead,indices],'climatology':normal}
                if matched.startswith('persistence'):
                    methods['persistence']=prior
                for method,pred in methods.items():
                    stats=error_rows(target,pred,normal,high)
                    rows.append(dict(fold=fold,lead_hours=h,group=group,panel=matched,method=method,**stats))
            if group in ('south','north'):
                other=groups['north' if group=='south' else 'south']
                projected_normal=np.full_like(y,np.mean(clim[lead,other]))
                projected_high=np.full_like(y,np.mean(threshold[lead,other]))
                methods={'raw':table['raw'][:,lead,indices],'mos':table['mos'][:,lead,indices],
                         'other_region_climatology':projected_normal}
                for method,pred in methods.items():
                    stats=error_rows(y,pred,projected_normal,projected_high)
                    rows.append(dict(fold=fold,lead_hours=h,group=group,panel='holdout_climatology_transfer',
                                     method=method,**stats))
    return rows


def write_rows(path,rows):
    columns=list(dict.fromkeys(k for r in rows for k in r))
    part=path.with_suffix('.part')
    with part.open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,columns)
        writer.writeheader()
        writer.writerows(rows)
    part.replace(path)


def run(destination=OUT):
    started=perf_counter()
    destination.mkdir(parents=True,exist_ok=True)
    if (destination/'V77_FRENCH_BENCHMARK_VERIFICATION.json').exists():
        raise FileExistsError('Use a new output directory to reproduce existing benchmark results')
    plan,pin=sealed_scope(PLAN)
    gate=json.loads((OUT/'V77_FRANCE_RETROSPECTIVE_GATE.json').read_bytes())
    if gate['protocol_sha256']!=pin or gate['status']!='PASS_RETROSPECTIVE_E1A_HOURLY':
        raise ValueError('Retrospective scope is not qualified')
    for path,want in gate['evidence_sha256'].items():
        if digest(OUT/path)!=want:
            raise ValueError('Qualification evidence changed')
    local=private()
    stages=list(schedule(plan))
    acquisitions=[vetted_receipt(OUT/f'V77_FRANCE_BATCH_{i+1}.json',local,pin) for i in range(len(stages))]
    qualification,targets=data_inventory()
    if not qualification['verified_observation_support_pass']:
        raise ValueError('Retrospective observations no longer meet support gate')
    sites=plan['stations']['south']+plan['stations']['north']
    leads=plan['horizons_hours']
    north_data=json.loads((OUT/'V77_FRANCE_SOURCE_PROBE.json').read_bytes())['responses'][0]['metadata']
    # Coordinates come from the independent monitoring providers.
    coords={r['site']:(r['latitude'],r['longitude']) for r in north_data}
    v76_support=OUT.parent/'AIRQ_ASTRA_V7_6_ACQUISITION_20261204'/'V76_STATION_SUPPORT.csv'
    with v76_support.open(encoding='utf-8',newline='') as file:
        for r in csv.DictReader(file):
            if r['station'] in plan['stations']['south']:
                coords[r['station']]=float(r['latitude']),float(r['longitude'])
    point={}
    inventory=[]
    for (_,cycles),receipt in zip(stages,acquisitions,strict=True):
        if receipt['status']!='DOWNLOADED':
            raise ValueError('Forecast inventory has not completed')
        panel,n=read_forecasts(local/receipt['file'],cycles,sites,coords)
        point.update(panel)
        inventory.append(dict(**n,asset_sha256=receipt['sha256'],asset_bytes=receipt['bytes']))
    folds=('winter','summer')
    audit=[]
    matched={}
    shifted={}
    for fold in folds:
        issue_days=sorted(dates(plan['dates'][fold]))
        before=array_panel(issue_days,sites,leads,targets[fold],point,plan['origin_hour_utc'])
        after=array_panel(issue_days,sites,leads,targets[fold],point,plan['origin_hour_utc'],delta=1)
        counts=np.isfinite(before['target']).sum(axis=0)
        for j,lead in enumerate(leads):
            for k,site in enumerate(sites):
                audit.append(dict(fold=fold,site=site,lead_hours=lead,scheduled=len(issue_days),matched=int(counts[j,k])))
        matched[fold]=before
        common=np.isfinite(before['target'])&np.isfinite(after['target'])
        shifted[fold]=({k:np.where(common,v,np.nan) for k,v in before.items()},
                       {k:np.where(common,v,np.nan) for k,v in after.items()})
    supported=all(row['matched']>=plan['minimum_matched_days_per_station_and_lead_for_each_fold'] for row in audit)
    write_rows(destination/'V77_FRENCH_MATCHED_SUPPORT.csv',audit)
    proof=dict(protocol_sha256=pin,forecast_inventory=inventory,matching_gate_pass=supported,fit_or_scoring=False)
    if not supported:
        proof['status']='FAIL_MATCHED_STATION_SUPPORT'
        atomically(destination/'V77_FRENCH_BENCHMARK_VERIFICATION.json',proof)
        return proof
    climat, threshold=climatology(targets['training'],sites,leads,plan['dates']['training'],plan['origin_hour_utc'])
    groups={'all':list(range(len(sites)))}
    groups.update({name:[sites.index(s) for s in panel] for name,panel in plan['stations'].items()})
    groups.update({site:[i] for i,site in enumerate(sites)})
    stats=[]
    for fold in folds:
        stats.extend(results_for(fold,matched[fold],leads,groups,climat,threshold))
    intervals=[]
    spec=plan['bootstrap']
    for block in [spec['primary_block_days'],*spec['sensitivity_block_days']]:
        d,lo,hi=interval_family([matched[f] for f in folds],spec['draws'],block,spec['seed'])
        for row,(fold,lead) in enumerate((f,h) for f in folds for h in leads):
            p0,p1=(paired_skill(table)[leads.index(lead)] for table in shifted[fold])
            intervals.append(dict(fold=fold,lead_hours=lead,block_days=block,draws=spec['draws'],
                                  MSE_skill_mos_over_raw=d[row],familywise_low=lo[row],familywise_high=hi[row],
                                  matched_endpoint_sensitivity_primary=p0,matched_endpoint_sensitivity_later=p1))
    write_rows(destination/'V77_FRENCH_BENCHMARK_RESULTS.csv',stats)
    write_rows(destination/'V77_FRENCH_BENCHMARK_UNCERTAINTY.csv',intervals)
    proof.update(status='RETROSPECTIVE_COMPARE_COMPLETED',fit_or_scoring=True,observational_episodes_independent=False,
                 method_fit='Training-only site-hour climatology and event percentile',
                 results_rows=len(stats),uncertainty_rows=len(intervals),operational_claim=False,
                 wall_seconds=perf_counter()-started)
    atomically(destination/'V77_FRENCH_BENCHMARK_VERIFICATION.json',proof)
    return proof


if __name__=='__main__':
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    print(json.dumps(run(parser.parse_args().out)))
