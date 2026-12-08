"""Register training-only station selection before opening new Tamil Nadu months."""

from calendar import monthrange
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
import json
from time import perf_counter

import numpy as np

from .contract import digest
from .v6_observation_evidence import cache_index
from .v6_recovery_sources import CACHE as OLD_CACHE
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import BoundedCache
from .v65_common import CACHE, OUT, scope
from .v65_india import keyless_metadata, qc_station_month, rows
from .v65_uk_information import evaluate, fit_and_predict, panel

CONFIG=OUT/'TN_CLOCK_ALIGNED_SUPPLEMENT.json'


def select(train,spec):
    total=len(range(spec['issue_days_inclusive'][0],spec['issue_days_inclusive'][1]+1))*len(spec['fit_months'])
    counts=[]; selected=[]
    for geo,pick in (('chennai',2),('other',1)):
        valid=[]
        for site in sorted(spec['roster_preflight'][geo]):
            subset=[r for r in train if r['site']==site]
            n=[sum(r['lead']==h for r in subset) for h in spec['leads']]
            months=len({r['month'] for r in subset})
            check=dict(site=site,geo=geo,support_fraction=min(n)/total,months=months,eligible=min(n)/total>=.75 and months==4)
            counts.append(check)
            if check['eligible']:
                valid.append(check)
        selected.extend(r['site'] for r in sorted(valid,key=lambda r:(-r['support_fraction'],r['site']))[:pick])
    return selected,counts


def blocks(rows):
    by_month=defaultdict(lambda:np.zeros((3,2)))
    for r in rows:
        time=datetime.fromisoformat(r['issue_utc']); group=(time.day-6)//7
        by_month[time.month][group]+=[(r['ar_history']-r['pm25'])**2,(r['climatology']-r['pm25'])**2]
    rng=np.random.default_rng(6530)
    output=np.zeros((4000,2)); point=np.zeros(2)
    for month in sorted(by_month):
        matrix=by_month[month]
        output+=matrix[rng.integers(0,3,size=(4000,3))].sum(axis=1)
        point+=matrix.sum(axis=0)
    q=np.quantile(1-output[:,0]/output[:,1],[.025,.975])
    return dict(paired_skill=float(1-point[0]/point[1]),lower=float(q[0]),upper=float(q[1]),blocks=3*len(by_month))


def run():
    scope()
    start=perf_counter()
    seal=digest(CONFIG)
    if seal!=CONFIG.with_suffix('.sha256').read_text(encoding='ascii').strip():
        raise ValueError('Supplementary research scope changed')
    spec=json.loads(CONFIG.read_bytes()); cache=BoundedCache(CACHE/'xkdr',spec['max_cache_bytes'],timeout=12)
    previous=cache.received
    source,receipt=next((p,r) for p,r in cache_index(OLD_CACHE/'princeton_reference').values() if r['request_class']=='princeton_xkdr_tn_metadata')
    if digest(source)!=receipt['sha256']:
        raise ValueError('Provider registry bytes changed')
    registry={r['station_id']:r for r in rows(source.read_bytes())}
    token=receipt['request_headers']['Authorization'].split(' ',1)[1]

    def load(year,months,sites):
        def read(job):
            sid,month=job
            r=registry[sid]
            if not (r['source']=='cpcb_caaqm' and r['latitude'] and r['longitude']):
                raise ValueError('Identity missing from bounded provider roster')
            raw,receipt=keyless_metadata(cache,'measurements',dict(station=sid,parameter='PM2.5',
                start=f'{year}-{month:02}-01',end=f'{year}-{month:02}-{monthrange(year,month)[1]:02}',format='csv'),token,110_000)
            valid,_,notes=qc_station_month(rows(raw),sid)
            return sid,month,valid,dict(site=sid,year=year,month=month,sha256=receipt['sha256'],rows=notes['n_raw'],valid=len(valid))
        jobs=[(s,m) for s in sites for m in months]
        data=defaultdict(dict); receipts=[]
        with ThreadPoolExecutor(6) as pool:
            for sid,month,valid,receipt in pool.map(read,jobs):
                data[sid].update(valid); receipts.append(receipt)
        days=range(spec['issue_days_inclusive'][0],spec['issue_days_inclusive'][1]+1)
        return panel(data,[datetime(year,m,d,0,30,tzinfo=UTC) for m in months for d in days],{},3),receipts

    fit,train_sources=load(spec['fit_year'],spec['fit_months'],sorted(set(sum(spec['roster_preflight'].values(),[]))))
    sites,counts=select(fit,spec)
    write_csv(OUT/'TN_SUPPLEMENT_TRAINING_SCREEN.csv',counts)
    sealfile=OUT/'TN_SUPPLEMENT_FROZEN_STATIONS.json'
    scope_receipt=dict(sites=sites,protocol_sha256=seal,selection_data_year=2022,selection_sources=train_sources)
    if sealfile.exists():
        if json.loads(sealfile.read_bytes())!=scope_receipt:
            raise ValueError('Station selection changed during resume')
    else:
        write_json(sealfile,scope_receipt)
    if len(sites)!=3:
        write_json(OUT/'TN_SUPPLEMENT_EXECUTION.json',dict(status='TRAINING_COVERAGE_GATE_FAILED',selected_sites=sites,scored_rows=0,
            protocol_sha256=seal,total_xkdr_bytes=cache.received,added_xkdr_bytes=cache.received-previous,wall_seconds=perf_counter()-start))
        return
    val,val_sources=load(spec['validation_year'],spec['validation_months'],sites)
    fit=[r for r in fit if r['site'] in sites]
    support=[dict(rows=len(r),scheduled=720,origins=len({x['issue_utc'] for x in r}),months=len({x['month'] for x in r}),
        minimum_site_lead=min(sum(x['site']==s and x['lead']==h for x in r) for s in sites for h in spec['leads'])) for r in (fit,val)]
    result=dict(status='MATCHED_SUPPORT_GATE_FAILED',support=support,selected_sites=sites,scored_rows=0,
                verified_operational_history_rows=0,protocol_sha256=seal,total_xkdr_bytes=cache.received,
                added_xkdr_bytes=cache.received-previous,wall_seconds=perf_counter()-start)
    write_csv(OUT/'TN_SUPPLEMENT_SOURCE_RECEIPTS.csv',train_sources+val_sources)
    if all(s['rows']/s['scheduled']>=.7 and s['origins']>=72 and s['months']==4 and s['minimum_site_lead']>=20 for s in support):
        predictions=[]
        for lead in spec['leads']:
            predictions.extend(fit_and_predict([r for r in fit if r['lead']==lead],[r for r in val if r['lead']==lead],sites,False))
        metrics,events=[],[]
        for lead in ('all',*spec['leads']):
            m,e=evaluate([r for r in predictions if lead in ('all',r['lead'])],['climatology','persistence','damped_persistence','ar_history'])
            metrics.extend(dict(lead=lead,**row) for row in m); events.extend(dict(lead=lead,**row) for row in e)
        write_csv(CACHE/'tn_supplement_private_predictions.csv',predictions)
        write_csv(OUT/'TN_SUPPLEMENT_METRICS.csv',metrics); write_csv(OUT/'TN_SUPPLEMENT_EVENTS.csv',events)
        result.update(status='COMPLETED_EXPLORATORY_ASSUMED_LATENCY',scored_rows=len(predictions),interval=blocks(predictions))
    write_json(OUT/'TN_SUPPLEMENT_EXECUTION.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    run()
