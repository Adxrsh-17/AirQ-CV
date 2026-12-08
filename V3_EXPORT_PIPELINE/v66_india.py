"""A location-based CUPI-G transfer check and per-station XKDR readiness."""

from collections import defaultdict
import csv
from datetime import timedelta
import io
import json
from pathlib import Path
from time import perf_counter
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from .contract import digest, utc
from .v6_cupig_audit import finite_hour_ends
from .v6_observation_evidence import cache_index
from .v6_recovery_sources import OUT as V64
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import BoundedCache, HOUR
from .v6_uk_benchmark import records
from .v65_common import CACHE as V65_CACHE, OUT as V65
from .v65_feasibility import campaign_archive
from .v65_india import qc_station_month, rows
from .v66_common import CACHE, HOURS, OUT, calendar, scope
from .v66_events import compute_parts, ordered_calibration, score_event, summaries
from .v66_history import build_panel, forecast, interval, point_tables


INDIA=OUT/'INDIA_LOCATION_AND_CLOCK_PROTOCOL.json'
LOCATIONS=OUT/'CUPIG_PUBLISHED_2023_LOCATIONS.csv'
METHODS=['climatology','damped','v65_ar','hgb']


def geography(longitude,precision=.05):
    if longitude+precision<=76.1:
        return 'west'
    if longitude-precision>=76.6:
        return 'east'
    return 'buffer'


def roster():
    early=records(V64/'CUPIG_STATION_CROSSWALK.csv'); later=records(LOCATIONS)
    both={r['site']:r for r in later}
    output=[]
    for y,records_ in ((2022,early),(2023,later)):
        for r in records_:
            site=r['site']; role=geography(float(r['lon'])) if site!='NS-23' else 'unresolved'
            output.append(dict(year=y,site=site,lat=r['lat'],lon=r['lon'],role=role,
                matched_location_code_only=y==2022 and site in both,physical_instrument_continuity_verified=False))
    selected={y:{r['site'] for r in output if r['year']==y and r['role']==role} for y,role in ((2022,'west'),(2023,'east'))}
    if selected[2022]&selected[2023]:
        raise ValueError('Site-code identity crosses geographic holdout')
    write_csv(OUT/'CUPIG_LOCATION_SAFETY_AUDIT.csv',output)
    return selected,sum(r['matched_location_code_only'] for r in output)


def cupig(site_ids,year,dates):
    # V6.5 cache must already contain both campaigns. Verify both before exposing values.
    expected={2022:'f29bbbecb99cb2a9bb0a4bc95fdc8be4f97d2dc907342003e8d8657de0739b13',
              2023:'8efefa677f58255f7bc6a3bc00a9d8666be906502fa513b0d0b0c7e4b81074e9'}[year]
    # The earlier helper has a network branch for 2023. Use its verified cache directly.
    source=V65_CACHE/'cupig'
    if year==2022:
        data,receipt=campaign_archive(None,year)
    else:
        path,receipt=cache_index(source)[expected]
        data=path.read_bytes()
    import hashlib
    if hashlib.sha256(data).hexdigest()!=expected:
        raise ValueError('Campaign source bytes differ')
    allowed={i+j*HOUR for i in dates for j in range(-74,73)}
    observations={}
    with ZipFile(io.BytesIO(data)) as z:
        for file in z.namelist():
            if not file.endswith('.csv') or '/._' in file:
                continue
            name=Path(file).stem.removeprefix('CUPIG_')
            if name not in site_ids:
                continue
            product=z.read(file); accepted,_=finite_hour_ends(product,allowed)
            cells=csv.reader(io.StringIO(product.decode('utf-8-sig'))); next(cells); next(cells)
            observations[name]={stamp:float(r[2]) for r in cells if len(r)>2 and r[1] and
                                 (stamp:=utc(r[1].replace('/','-')+'+00:00')) in accepted}
    if set(observations)!=site_ids:
        raise ValueError('Campaign members and selected published sites disagree')
    return observations


def xkdr():
    observation=defaultdict(dict); audit=[]
    for path,r in cache_index(V65_CACHE/'xkdr').values():
        if '/v1/measurements?' not in r['url']:
            continue
        filters=parse_qs(urlsplit(r['url']).query)
        start=filters['start'][0]; y,m=map(int,start[:7].split('-'))
        if y not in (2022,2023) or m not in (1,4,7,10):
            continue
        s=filters['station'][0]
        if digest(path)!=r['sha256']:
            raise ValueError('XKDR original observations changed')
        obs,_,details=qc_station_month(rows(path.read_bytes()),s)
        observation[(s,y)].update(obs)
        dates=calendar([y],[m],3,25,30)
        support=build_panel({s:obs},dates,history_days=3)
        audit.append(dict(station=s,year=y,month=m,eligible_hour_rows=len(obs),source_rows=details['n_raw'],
            origins=len({r['issue_utc'] for r in support}),matched_cases=len(support),scheduled=len(dates)*3,source_sha256=r['sha256']))
    write_csv(OUT/'XKDR_STATION_SEASONAL_SUPPORT.csv',sorted(audit,key=lambda r:(r['station'],r['year'],r['month'])))
    return observation


def support(panel,dates,sites):
    return dict(rows=len(panel),scheduled_rows=len(dates)*len(sites)*3,
                sites=len({r['site'] for r in panel}),months=len({r['month'] for r in panel}),
                origins=len({r['issue_utc'] for r in panel}),fraction=len(panel)/(len(dates)*len(sites)*3))


def benchmark(tag,train,test,sites,settings):
    estimate=[]; events=[]; event_settings=[]
    if max(r['target_end_utc'] for r in train)>min(r['issue_utc'] for r in test):
        raise ValueError('Indian train/test chronology overlaps')
    with threadpool_limits(limits=2):
        for lead in HOURS:
            part=[r for r in train if r['lead']==lead]; future=[r for r in test if r['lead']==lead]
            estimate.extend(dict(r,fold='2023') for r in forecast(part,future,sites,METHODS))
            early,cal=ordered_calibration(part)
            parts=compute_parts(early,cal,future,sites)
            pooled=float(np.quantile([r['pm25'] for r in early],.9))
            ids=sorted({r['site'] for r in early+cal+future})
            for k,v in (('p90',pooled),('gt60',settings['india_health_threshold'])):
                result,log=score_event(early,cal,future,sites,parts,k,{s:v for s in ids})
                events.extend(dict(r,fold='2023') for r in result)
                event_settings.append(dict(lead=lead,**log))
    write_csv(OUT/(tag+'_METRICS.csv'),point_tables(estimate,METHODS))
    contrasts=[dict(lead=lead,**interval([r for r in estimate if lead in ('all',r['lead'])],arm,'damped','india'))
               for lead in ('all',*HOURS) for arm in ('v65_ar','hgb')]
    write_csv(OUT/(tag+'_UNCERTAINTY.csv'),contrasts)
    metrics,reliability,curve,quantiles,unc=summaries(events,settings,'india')
    for name,data in [('EVENTS',metrics),('EVENTS_RELIABILITY',reliability),('EVENTS_PR',curve),('EVENTS_QUANTILES',quantiles),('EVENTS_UNCERTAINTY',unc)]:
        if data:
            write_csv(OUT/(tag+'_'+name+'.csv'),data)
    # Private predictions are sufficient for independent checking subject to source permissions.
    write_csv(CACHE/(tag+'_PRIVATE_POINT_PREDICTIONS.csv'),estimate)
    write_csv(CACHE/(tag+'_PRIVATE_EVENT_PREDICTIONS.csv'),events)
    write_json(OUT/(tag+'_EVENT_CALIBRATION.json'),event_settings)
    return dict(scored_rows=len(estimate),validation_origins=len({r['issue_utc'] for r in estimate}))


def run():
    start=perf_counter(); protocol=scope()
    for p in (INDIA,LOCATIONS):
        if digest(p)!=p.with_suffix('.sha256').read_text(encoding='ascii').strip():
            raise ValueError('Indian protocol or documented locations changed')
    selected,replicas=roster()
    dates={y:calendar([y],[9,10,11],3,25,30) for y in (2022,2023)}
    panels={y:build_panel(cupig(selected[y],y,dates[y]),dates[y],history_days=3) for y in dates}
    checks={y:support(panels[y],dates[y],selected[y]) for y in dates}
    passed=all(v['fraction']>=.70 and v['months']==3 and v['sites']>=5 and v['origins']>=(36 if y==2022 else 24) for y,v in checks.items())
    result=dict(cupig=dict(passes=passed,shared_location_code_candidates=replicas,support=checks,scored_rows=0),
                independent_reads=0,princeton_promoted_rows=0,new_outcome_bytes=0)
    if passed:
        result['cupig'].update(benchmark('CUPIG_LOCATION_TRANSFER',panels[2022],panels[2023],[],protocol['events']))
    obs=xkdr(); candidate='site_5361'
    dates={y:calendar([y],[1,4,7,10],3,25,30) for y in (2022,2023)}
    panels={y:build_panel({candidate:obs[candidate,y]},dates[y],history_days=3) for y in dates}
    checks={y:support(panels[y],dates[y],{candidate}) for y in dates}
    passed=all(v['fraction']>=.70 and v['months']==4 and v['origins']>=72 for v in checks.values())
    result['xkdr_arumbakkam']=dict(passes=passed,support=checks,scored_rows=0)
    if passed:
        result['xkdr_arumbakkam'].update(benchmark('XKDR_ARUMBAKKAM',panels[2022],panels[2023],[candidate],protocol['events']))
    result['wall_seconds']=perf_counter()-start
    write_json(OUT/'INDIA_EXECUTION.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    run()
