"""Reconcile the independent audit and screen cached Indian overlap without fitting."""

from collections import defaultdict
from itertools import combinations
import json
from time import perf_counter
from urllib.parse import parse_qs, urlsplit

import numpy as np
from sklearn.metrics import average_precision_score

from .contract import digest, utc
from .v6_observation_evidence import cache_index
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import HOUR
from .v6_uk_benchmark import records
from .v65_common import CACHE as V65_CACHE, OUT as V65_OUT
from .v65_india import qc_station_month, rows
from .v67_short import LEADS, OUT as OLD
from .v67_sources import distance
from .v68_inputs import OUT, scope


def audit():
    point=records(OLD/'UK_SHORT_PREDICTIONS.csv'); event=records(OLD/'UK_SHORT_EVENTS.csv')
    key=lambda r:(r['site'],r['lead'],r['issue'])
    matched={key(r):r for r in point}
    assert len(matched)==len(point)==len(event) and len(set(map(key,event)))==len(event)
    for r in event:
        other=matched[key(r)]
        if any(r[k]!=other[k] for k in ('y','cutoff','terminal','fold')):
            raise ValueError('Frozen audit records disagree on matched support')
    summary=[]; seasonal=[]; peer=[]
    for lead in LEADS:
        for fold in ('all','1','2'):
            panel=[r for r in event if int(r['lead'])==lead and fold in ('all',r['fold'])]
            y=np.array([r['actual']=='1' for r in panel]); alert=np.array([r['history_event_alert']=='True' for r in panel]);
            margin=np.array([float(matched[key(r)]['persistence'])-float(r['threshold']) for r in panel])
            interval=np.array([float(r['low'])<=float(r['y'])<=float(r['high']) for r in panel]); prob=[float(r['history_event']) for r in panel]
            new=y&(margin<=0); ongoing=y&(margin>0)
            summary.append(dict(lead=lead,fold=fold,cases=len(y),events=int(y.sum()),new=int(new.sum()),ongoing=int(ongoing.sum()),
                                new_recall=float(alert[new].mean()),ongoing_recall=float(alert[ongoing].mean()),history_ap=float(average_precision_score(y,prob)),
                                persistence_ap=float(average_precision_score(y,margin)),marginal_coverage=float(interval.mean()),event_coverage=float(interval[y].mean())))
        for key_ ,months in [('DJF',(12,1,2)),('MAM',(3,4,5)),('JJA',(6,7,8)),('SON',(9,10,11))]:
            filtered=[r for r in point if int(r['lead'])==lead and utc(r['issue']).month in months]
            loss=[sum((float(r[m])-float(r['y']))**2 for r in filtered) for m in ('ar','damped')]
            seasonal.append(dict(lead=lead,season=key_,cases=len(filtered),ar_skill_vs_damped=1-loss[0]/loss[1]))
    diagnostic=records(OLD/'V67_NONDEPLOYABLE_HEADROOM_PREDICTIONS.csv')
    for lead in LEADS:
        sample=[r for r in diagnostic if int(r['lead'])==lead and r['panel']=='future_peer']
        loss=[sum((float(r[m])-float(r['y']))**2 for r in sample) for m in ('future_peer','ar_peer')]
        peer.append(dict(lead=lead,support=len(sample),diagnostic_skill_vs_ar_peer=1-loss[0]/loss[1],deployable=False))
    write_csv(OUT/'V68_V67_AUDIT_EVENTS.csv',summary); write_csv(OUT/'V68_V67_AUDIT_SEASONAL.csv',seasonal); write_csv(OUT/'V68_V67_AUDIT_HEADROOM.csv',peer)
    return len(matched)


def india():
    sites={'site_5361','site_293','site_5362'}; coverage=defaultdict(set); audit=[]
    for p,r in cache_index(V65_CACHE/'xkdr').values():
        if '/v1/measurements?' not in r['url']: continue
        q=parse_qs(urlsplit(r['url']).query); station=q['station'][0]; year,month=map(int,q['start'][0][:7].split('-'))
        if station not in sites or year not in (2022,2023) or month not in (1,4,7,10): continue
        if digest(p)!=r['sha256']: raise ValueError('Unexpected Indian payload vintage')
        valid,_,_=qc_station_month(rows(p.read_bytes()),station)
        times={t for t in valid if t.year==year and t.month==month}
        coverage[station,year,month].update(times)
        audit.append(dict(station=station,year=year,month=month,hours=len(times),source_sha=r['sha256']))
    geometry={r['station_id']:r for r in records(V65_OUT/'TN_STATION_IDENTITIES.csv') if r['station_id'] in sites}
    out=[]
    for ids in [*combinations(sorted(sites),2),tuple(sorted(sites))]:
        separations=[distance(*(float(geometry[s][field]) for s in (a,b) for field in ('latitude','longitude'))) for a,b in combinations(ids,2)]
        for y in (2022,2023):
            for m in (1,4,7,10):
                shared=set.intersection(*(coverage[s,y,m] for s in ids))
                eligible=sum(all(t-i*HOUR in shared for i in range(24)) for t in shared)
                out.append(dict(stations='+'.join(ids),year=y,month=m,overlap_hours=len(shared),complete_trailing_24h_ends=eligible,
                                min_km=min(separations),max_km=max(separations),independent_exact_clock_all_sites=False))
    write_csv(OUT/'V68_INDIA_STATION_MASKS.csv',audit); write_csv(OUT/'V68_INDIA_OVERLAP.csv',out)
    return len(audit)


def run():
    start=perf_counter(); scope()
    result=dict(v67_audit_cases=audit(),india_slices=india(),seconds=perf_counter()-start,independent_payloads=False)
    write_json(OUT/'V68_AUDIT_EXECUTION.json',result); print(json.dumps(result),flush=True)


if __name__=='__main__':
    run()
