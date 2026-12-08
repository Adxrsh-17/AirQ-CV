"""Station-specific Indian support and retrospective campaign comparability."""

from collections import defaultdict
import json
from time import perf_counter
from urllib.parse import parse_qs, urlsplit

import numpy as np

from .contract import digest
from .v6_observation_evidence import cache_index
from .v6_recovery_sources import CACHE as V64_CACHE
from .v6_surface_pilot import write_csv, write_json
from .v6_uk_benchmark import records
from .v65_common import CACHE as V65_CACHE
from .v65_india import qc_station_month, rows
from .v66_common import OUT as V66, calendar
from .v66_india import cupig
from .v67_short import OUT, scope
from .v67_sources import distance


def candidate_pairs(locations):
    early={r['site']:r for r in locations if r['year']=='2022'}
    later={r['site']:r for r in locations if r['year']=='2023'}
    rows_=[]
    for site in sorted(early.keys() & later.keys()):
        a,b=early[site],later[site]
        r1,c1,r2,c2=(float(r[name]) for r in (a,b) for name in ('lat','lon'))
        km=distance(r1,c1,r2,c2)
        # Apply half a printed 0.1-degree step in both axes for each campaign.
        span=max(distance(r1+x,c1+y,r2-x,c2-y) for x in (-.05,.05) for y in (-.05,.05))
        opts=dict(site=site,center_distance_km=km,upper_coordinate_bound_km=span,
                  matching_status='LOCATION_CANDIDATE' if km<=10 and 'unresolved' not in (a['role'],b['role']) else 'AMBIGUOUS',
                  exact_device_continuity=False)
        rows_.append(opts)
    return rows_


def campaign_comparability(locations):
    pairs=candidate_pairs(locations); sites={r['site'] for r in pairs if r['matching_status']=='LOCATION_CANDIDATE'}
    dates={y:calendar([y],[9,10,11],3,25,30) for y in (2022,2023)}
    series={y:cupig(sites,y,dates[y]) for y in dates}
    summary=[]
    for m in (9,10,11):
        for y in dates:
            vals=[v for s in sites for t,v in series[y][s].items() if t.year==y and t.month==m]
            q=np.quantile(vals,[.1,.5,.9,.99])
            summary.append(dict(year=y,month=m,stations=len(sites),hours=len(vals),p10=float(q[0]),p50=float(q[1]),p90=float(q[2]),p99=float(q[3]),above_60=float(np.mean(np.array(vals)>60))))
    for row in pairs:
        s=row['site']
        row.update(accepted_hours_2022=len(series[2022].get(s,{})),accepted_hours_2023=len(series[2023].get(s,{})))
    return pairs,summary


def station_support():
    result=[]
    for path,r in cache_index(V65_CACHE/'xkdr').values():
        if '/v1/measurements?' not in r['url']:
            continue
        query=parse_qs(urlsplit(r['url']).query); site=query['station'][0]
        year,month=map(int,query['start'][0][:7].split('-'))
        if year not in (2022,2023) or month not in (1,4,7,10):
            continue
        if digest(path)!=r['sha256']:
            raise ValueError('Research observations changed')
        obs,_,details=qc_station_month(rows(path.read_bytes()),site)
        days=defaultdict(int)
        for t in obs:
            if t.year==year and t.month==month:
                days[t.day]+=1
        result.append(dict(site=site,year=year,month=month,retained_hours=sum(days.values()),full_days=sum(n==24 for n in days.values()),
                           days_with_18_hours=sum(n>=18 for n in days.values()),raw_rows=details['n_raw'],archive_sha256=r['sha256']))
    return sorted(result,key=lambda r:(r['site'],r['year'],r['month']))


def regimes(rows_):
    vals=[r for r in rows_ if r['chemistry_target_pair']=='1']
    result=[]
    for lead in (24,48,72):
        for lower,upper in ((0,60),(60,150),(150,float('inf'))):
            picked=[r for r in vals if int(r['lead_h'])==lead and lower<float(r['pm25_ug_m3'])<=upper]
            if not picked:
                continue
            observed=np.array([float(r['pm25_ug_m3']) for r in picked]); predicted=np.array([float(r['raw_gefs_ug_m3']) for r in picked]); delta=predicted-observed
            result.append(dict(lead=lead,regime=f'({lower},{upper}]',cases=len(delta),issues=len({r['issue_utc'] for r in picked}),
                               average_pm25=float(observed.mean()),average_gefs=float(predicted.mean()),bias=float(delta.mean()),rmse=float(np.sqrt(np.mean(delta*delta)))))
    return result


def run():
    start=perf_counter(); scope('PRIVILEGED_DIAGNOSTIC')
    pairs,support=campaign_comparability(records(V66/'CUPIG_LOCATION_SAFETY_AUDIT.csv'))
    xkdr=station_support()
    result=regimes(records(V64_CACHE/'cupig_private_pairs.csv'))
    for name,data in [('V67_CUPIG_LOCATION_CANDIDATES',pairs),('V67_CUPIG_CAMPAIGN_DISTRIBUTIONS',support),('V67_CUPIG_GEFS_REGIMES',result),('V67_XKDR_STATION_MONTH_SUPPORT',xkdr)]:
        write_csv(OUT/f'{name}.csv',data)
    report=dict(wall_seconds=perf_counter()-start,location_candidates=sum(r['matching_status']=='LOCATION_CANDIDATE' for r in pairs),
                exact_instrument_matches=0,xkdr_stations=len({r['site'] for r in xkdr}),xkdr_month_station_records=len(xkdr),
                live_predictor_capture=False,independent_cohort_reads=False,new_observation_bytes=0)
    write_json(OUT/'V67_INDIA_EXECUTION.json',report); print(json.dumps(report),flush=True)


if __name__=='__main__':
    run()
