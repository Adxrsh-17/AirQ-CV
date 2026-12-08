"""Match GFS/GEFS predictors, and measure separately labelled privileged headroom."""

from collections import defaultdict
from datetime import UTC, datetime, timedelta
import json
from math import hypot
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .contract import digest, utc
from .v6_observation_evidence import cache_index
from .v6_recovery_sources import OUT as V64
from .v6_surface_gefs import decode_sample
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import HOUR
from .v6_uk_acquire import CACHE as V63_CACHE, OUT as V63, config
from .v66_common import OUT as V66
from .v67_short import CACHE, FOLDS, LEADS, OUT, chronological, forecast, merge, monitors, paired, panel, schedule, scope, score, serial
from .v67_sources import GEOS_START, distance, geos_parse, isd_parse


def load_receipts():
    weather={}; analysis={}
    receipt=json.loads((OUT/'V67_DIAGNOSTIC_ACQUISITION.json').read_bytes())
    for row in receipt['source_receipts']:
        if row['status']!='VERIFIED' or row['product'] not in ('ISD','GEOS-CF v1 replay'):
            continue
        year=row['year']; assert year in (2022,2023)
        wx=row['product']=='ISD'
        path,source=cache_index(CACHE/('isd' if wx else 'geos'))[row['sha256']]
        if digest(path)!=row['sha256'] or source['url']!=row['url']:
            raise ValueError('Diagnostic body changed')
        if wx:
            result,_,_=isd_parse(path.read_bytes(),row['station'],year)
            weather.setdefault(row['station'],{}).update(result)
        else:
            first=int((datetime(year,1,1,0,30,tzinfo=UTC)-GEOS_START)/HOUR)
            size=int((datetime(year+1,1,1,tzinfo=UTC)-datetime(year,1,1,tzinfo=UTC))/HOUR)
            ilat,ilon=round((row['lat']+90)*4),round((row['lon']+180)*4)
            result=geos_parse(path.read_bytes(),first,first+size-1,ilat,ilon)
            analysis.setdefault((ilat,ilon),{}).update(result)
    return weather,analysis


def issued_inputs(sites):
    chemistry={}; provenance=[]
    original=json.loads((V63/'uk_full_issue_receipts.json').read_bytes())
    local=cache_index(V63_CACHE/'objects')
    for r in original:
        issue=utc(r['issue_utc'])
        if issue.year!=2023 or r['status']!='VERIFIED_COMPLETE':
            continue
        cycle=utc(r['cycle_utc'])
        for lead in (6,12,24):
            part=r['leads'][str(lead+6)]; path,src=local[part['message_sha256']]
            if (digest(path)!=part['message_sha256'] or src['url']!=part['url'] or
                utc(part['valid_utc'])!=issue+lead*HOUR or utc(part['public_object_last_modified_utc'])>issue-timedelta(minutes=15)):
                raise ValueError('Issued GEFS receipt time or strength differs')
            point,_=decode_sample(path.read_bytes(),sites,cycle,lead+6)
            chemistry.update({(issue,sid,lead):value for sid,value in point.items()})
            provenance.append(dict(issue=issue.isoformat(),field='GEFS',lead=lead,sha=part['message_sha256']))
    for r in json.loads((V64/'UK_ADDED_FORECAST_RECEIPTS.json').read_bytes()):
        issue=utc(r['issue_utc']); cycle=utc(r['cycle_utc'])
        if issue.year!=2022:
            continue
        for lead in (6,12,24):
            k=str(lead+6); part=r['parts'][k]
            if max(utc(part['original_modified']),utc(part['index_modified']))>issue-timedelta(minutes=15) or cycle+int(k)*HOUR!=issue+lead*HOUR:
                raise ValueError('Reused GEFS field failed the issue cutoff')
            chemistry.update({(issue,sid,lead):value for sid,value in r['values'][k].items()})
            provenance.append(dict(issue=issue.isoformat(),field='GEFS',lead=lead,sha=part['message_sha256']))
    issued={}
    for r in json.loads((V66/'UK_ISSUED_WEATHER_RECEIPTS.json').read_bytes()):
        if 'error' in r:
            continue
        issue=utc(r['issue']); cycle=utc(r['cycle'])
        if (issue.year not in (2022,2023) or cycle+6*HOUR!=issue or
            max(utc(r['last_modified']),utc(r['idx_modified']))>issue-timedelta(minutes=15)):
            raise ValueError('Reused GFS field failed issue-time validation')
        for sid,p in r['values'].items():
            for lead in (12,24):
                issued[issue,sid,lead]=(p['u'],p['v'],np.log1p(p['pblh']),np.log1p(3600*p['rain']))
        provenance.append(dict(issue=issue.isoformat(),field='GFS snapshot valid +12h',lead=12,sha=r['catalogue_sha256']))
    return chemistry,issued,provenance


def labelled_extension(items,features,name):
    return [dict(r,**{name:features[row_key(r)]}) for r in items if row_key(r) in features]


def row_key(r):
    return r['issue'],r['site'],r['lead']


def comparisons(items,fields,arms,sites,split_weather=False):
    reports=[]; uncertainty=[]; predictions=[]; bounds=(FOLDS[0],FOLDS[2]) if split_weather else FOLDS
    for fold,(begin,end) in enumerate(zip(bounds[:-1],bounds[1:],strict=True),1):
        for lead in LEADS:
            fit,test=chronological(items,begin,end,lead)
            if split_weather and lead not in (6,12,24):
                continue
            for arm in arms:
                samples=fields[arm]
                fit_panel=labelled_extension(fit,samples,arm); test_panel=labelled_extension(test,samples,arm)
                minimum=10 if split_weather else 120
                if min(len({r['issue'] for r in group}) for group in (fit_panel,test_panel))<minimum:
                    continue
                numeric=forecast(fit_panel,test_panel,sites,arm)
                if arm=='gefs_calibrated':
                    numeric['gefs_raw']=np.array([r[arm][0] for r in test_panel])
                predicted=merge(test_panel,numeric,fold=fold,panel=arm)
                predictions.extend(predicted)
    by_arm=defaultdict(list)
    for row in predictions:
        by_arm[row['panel'],row['lead']].append(row)
    for (arm,lead),pred in by_arm.items():
        for fold in ('all',*sorted({r['fold'] for r in pred})):
            hold=[r for r in pred if fold in ('all',r['fold'])]
            for candidate in ('persistence','damped','ar','ar_peer',arm,*(['gefs_raw'] if arm=='gefs_calibrated' else [])):
                reports.append(dict(panel=arm,fold=fold,lead=lead,method=candidate,**score(hold,candidate)))
            for candidate in (arm,*(['gefs_raw'] if arm=='gefs_calibrated' else [])):
                for reference in ('ar','damped','ar_peer'):
                    uncertainty.append(dict(panel=arm,fold=fold,lead=lead,candidate=candidate,reference=reference,**paired(hold,candidate,reference)))
    return reports,uncertainty,predictions


def save_comparisons(prefix,reports):
    metrics,uncertainty,predictions=reports
    for suffix,rows in [('RESULTS',metrics),('UNCERTAINTY',uncertainty)]:
        if rows:
            write_csv(OUT/f'V67_{prefix}_{suffix}.csv',rows)
    if predictions:
        # Homogeneous columns keep methods identifiable across source-specific panels.
        common=set().union(*(r.keys() for r in predictions))-{'x'}
        for r in predictions:
            for key in common-r.keys(): r[key]=None
        write_csv(OUT/f'V67_{prefix}_PREDICTIONS.csv',serial(predictions))


def run():
    start=perf_counter(); scope(); scope('PRIVILEGED_DIAGNOSTIC')
    obs,_=monitors('UK'); sites=config()['sites']; ids=sorted(obs)
    full=panel(obs,list(schedule('UK')),1)
    weather,analysis=load_receipts(); issued_chem,issued_wx,provenance=issued_inputs(sites)
    meta={x['id']:x for x in sites}; features=defaultdict(dict); site_difference=[]
    for r in full:
        site=r['site']; terminal=r['terminal']; stamp=row_key(r); info=meta[site]
        others=[other[terminal] for peer,other in obs.items() if peer!=site and terminal in other]
        coordinates=round((info['lat']+90)*4),round((info['lon']+180)*4)
        w=weather.get(info['diagnostic_isd'],{}).get(terminal)
        c=analysis.get(coordinates,{}).get(terminal)
        if others:
            proxy=sum(others)/len(others)
            features['future_peer'][stamp]=(proxy,len(others))
        if w is not None:
            features['observed_weather'][stamp]=w
        if c is not None:
            features['replay_chemistry'][stamp]=(c,)
        if others and w is not None:
            features['peer_weather'][stamp]=(proxy,len(others),*w)
        if others and w is not None and c is not None:
            features['joint'][stamp]=(proxy,len(others),*w,c)
    for i,s in enumerate(ids):
        for other in ids[:i]:
            intersection={t for t in obs[s].keys() & obs[other].keys() if FOLDS[0]<t<=FOLDS[-1]}
            discrepancy=np.array([obs[s][t]-obs[other][t] for t in sorted(intersection)])
            site_difference.append(dict(first=s,second=other,hours=len(discrepancy),
                distance_km=distance(meta[s]['lat'],meta[s]['lon'],meta[other]['lat'],meta[other]['lon']),
                rmse=float(np.sqrt(np.mean(discrepancy**2))),mae=float(np.mean(np.abs(discrepancy))),bias=float(discrepancy.mean())))
    with threadpool_limits(limits=2):
        d=comparisons(full,features,('future_peer','observed_weather','replay_chemistry','peer_weather','joint'),ids)
        x=comparisons(full,{'gefs_calibrated':{k:(v,) for k,v in issued_chem.items()},'issued_weather':issued_wx},('gefs_calibrated','issued_weather'),ids,True)
    wind_errors=[]
    for (issue,s,lead),xv in issued_wx.items():
        if issue.year==2023 and lead==12 and (y:=weather.get(meta[s]['diagnostic_isd'],{}).get(issue+12*HOUR)) is not None:
            wind_errors.append(hypot(xv[0]-y[0],xv[1]-y[1]))
    save_comparisons('NONDEPLOYABLE_HEADROOM',d); save_comparisons('ISSUED_BASELINES',x)
    write_csv(OUT/'V67_MONITOR_SPATIAL_DISAGREEMENT.csv',site_difference); write_csv(OUT/'V67_ISSUED_SOURCE_RECEIPTS.csv',provenance)
    report=dict(wall_seconds=perf_counter()-start,headroom_rows=len(d[0]),issued_rows=len(x[0]),
                airport_gfs_vector_pairs=len(wind_errors),airport_gfs_vector_rmse=float(np.sqrt(np.mean(np.square(wind_errors)))) if wind_errors else None,
                independent_reads=False,diagnostics_are_deployable=False)
    write_json(OUT/'V67_DIAGNOSTIC_EXECUTION.json',report); print(json.dumps(report),flush=True)


if __name__=='__main__':
    run()
