"""Outcome-bounded acquisitions for the South Coast development expansion."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
import json
import math
import re
from time import perf_counter

from .contract import ROOT, digest
from .v6_observation_evidence import PM, cache_index, defra_time
from .v6_surface_pilot import write_json
from .v6_surface_sources import BoundedCache, HOUR
from .v6_uk_acquire import config
from .v67_sources import isd_parse, isd_query
from .v68_inputs import CACHE as EARLIER_CACHE, OUT as EARLIER, monitor_inputs, wind_issue

OUT=ROOT/'experiments/AIRQ_ASTRA_V6_9_NETWORK_20261202'
CACHE=EARLIER_CACHE.parent/'V6-9-Network-20261202'
PROTOCOL=OUT/'V69_DEVELOPMENT_PROTOCOL.json'


def scope():
    if digest(PROTOCOL)!=PROTOCOL.with_suffix('.sha256').read_text('ascii').strip():
        raise ValueError('V6.9 development protocol changed')
    return json.loads(PROTOCOL.read_bytes())


def sites():
    return [*config()['sites'],*scope()['roster']]


def rural_hours(body,year):
    source=iter(csv.reader(body.decode('utf-8-sig').splitlines()))
    supplied,clock,quality,station,header=[next(source) for _ in range(5)]
    if (not supplied[0].startswith('Data supplied by UK-AIR') or clock[0].strip()!='All Data GMT hour ending' or
        quality[0].strip()!='Rows begining ## are Provisional' or station[0].strip()!=
        'Chilbolton Observatory PM<sub>2.5</sub> particulate matter (Hourly measured) ug/m-3' or
        [x.strip() for x in header]!=['Date',*[f'{i:02d}:00' for i in range(1,25)]]):
        raise ValueError('CHBO datum title, timestamp, unit or quality legend changed')
    values={}; dates=set()
    for row in source:
        if not row or not row[0].strip() or row[0].lstrip().startswith('##'): continue
        if len(row)!=25: raise ValueError('CHBO row lacks exactly 24 hourly fields')
        now=datetime.strptime(row[0].strip(),'%d-%m-%Y').replace(tzinfo=UTC)
        if now.year!=year or now in dates: raise ValueError('CHBO has unregistered or duplicate date')
        dates.add(now)
        for j,v in enumerate(row[1:],1):
            try: x=float(v)
            except ValueError: continue
            if math.isfinite(x): values[now+j*HOUR]=x
    return values,clock[0].strip()


def column_hours(body,site,ends):
    source=iter(csv.reader(body.decode('utf-8-sig').splitlines()))
    _,clock,quality,station,header=[next(source) for _ in range(5)]
    if (clock[0].strip()!='All Data GMT hour ending' or
        re.sub(r'\s+','',','.join(quality)).lower()!='status:r=ratifiedp=provisional,p*=assupplied' or
        station[2]!=site['name'] or header[:2]!=['Date','time'] or header.count(PM)!=1):
        raise ValueError('Unexpected PM2.5 station, reporting clock or ratification contract')
    i=header.index(PM)
    if header[i+1:i+3]!=['status','unit']: raise ValueError('Missing PM2.5 status or unit')
    result={}; seen=set()
    for row in source:
        if not row or not row[0].strip(): continue
        t=defra_time(row[0],row[1]);
        if t not in ends or t in seen: raise ValueError('Unexpected or duplicate hour-end label')
        seen.add(t)
        if row[i+1].strip()!='R': continue
        unit=re.sub(r'\s+','',row[i+2].strip().lower().replace('µ','u').replace('³','3'))
        if unit not in ('ugm-3','ugm-3(bam)','ugm-3(ref.eq)','ug/m3','ug/m3(ref.eq)'): raise ValueError('Unverified PM2.5 unit')
        try: x=float(row[i])
        except ValueError: continue
        if math.isfinite(x): result[t]=x
    return result,clock[0].strip()


def monitor(network=False):
    rule=scope(); base,prior,_=monitor_inputs(); new={s['id']:s for s in rule['roster']}
    amendment=OUT/'V69_MONITOR_TRANSPORT_SIZE_AMENDMENT.json'
    amended=amendment.is_file() and digest(amendment)==amendment.with_suffix('.sha256').read_text('ascii').strip()
    rural=OUT/'V69_CHBO_HOURLY_FORMAT_AMENDMENT.json'
    compact=rural.is_file() and digest(rural)==rural.with_suffix('.sha256').read_text('ascii').strip()
    cache=BoundedCache(CACHE/'monitor',18_000_000 if amended else rule['budget']['monitor_bytes'],timeout=28)
    known={r['url']:(p,r) for p,r in cache_index(CACHE/'monitor').values()}
    def retrieve(key):
        site,year=key; url=f'https://uk-air.defra.gov.uk/datastore/data_files/site_data/{site}_{year}.csv?v=1'
        table=compact and site=='CHBO'
        if table: url=f'https://uk-air.defra.gov.uk/datastore/data_files/site_pol_data/CHBO_PM25_{year}.csv'
        if network:
            body,receipt=cache.get(url,350_000 if table else 4_500_000 if amended and site=='CHBO' else 2_250_000,request_class='v69_development_aurn')
        else:
            p,receipt=known[url]; body=p.read_bytes()
            if digest(p)!=receipt['sha256']: raise ValueError('Monitor body changed')
        first,last=(datetime(i,1,1,tzinfo=UTC) for i in (year,year+1))
        expected={first+j*HOUR for j in range(1,int((last-first)/HOUR)+1)}
        if table:
            values,clock=rural_hours(body,year)
        else:
            values,clock=column_hours(body,new[site],expected)
        return site,values,dict(site=site,year=year,hours=len(values),clock=clock,unit='ug m-3',sha256=receipt['sha256'],url=url)
    receipts=list(prior)
    with ThreadPoolExecutor(4) as pool:
        for site,values,r in pool.map(retrieve,[(s,y) for s in new for y in (2020,2021)]):
            base.setdefault(site,{}).update(values); receipts.append(r)
    return base,receipts,cache.received


def wind():
    rule=scope(); start=perf_counter(); grid_sites=sites()
    older=json.loads((EARLIER/'V68_WIND_RECOVERY_RECEIPTS.json').read_bytes())['receipts']
    reuse={r['issue'][:10] for r in older if r['status']=='VERIFIED'}
    oldcache=BoundedCache(EARLIER_CACHE/'wind',0,timeout=8)
    cache=BoundedCache(CACHE/'wind',rule['budget']['wind_bytes'],timeout=17)
    beginning=datetime(2021,5,5,tzinfo=UTC); days=[(beginning+timedelta(weeks=i)).date().isoformat() for i in range(35)]
    pilot=[d for d in days if int(d[-2:])<=7 or d in reuse]
    checkpoint=CACHE/'wind_checkpoints'; checkpoint.mkdir(parents=True,exist_ok=True)
    def task(day):
        path=checkpoint/(day+'.json')
        if path.is_file():
            old=json.loads(path.read_bytes())
            if old['protocol_sha256']==digest(PROTOCOL) and old['status']=='VERIFIED': return old
        item=wind_issue(oldcache if day in reuse else cache,day,grid_sites,(6,12)); item['reused_original']=day in reuse
        item['protocol_sha256']=digest(PROTOCOL); write_json(path,item); return item
    with ThreadPoolExecutor(7) as pool:
        first=list(pool.map(task,pilot))
        valid=sum(r['status']=='VERIFIED' for r in first)
        projected=(cache.received/max(len(set(pilot)-reuse),1))*len(set(days)-reuse)
        extend=valid>=8 and projected+5_000_000<=cache.limit
        rest=list(pool.map(task,[d for d in days if d not in pilot])) if extend else []
    data=dict(receipts=sorted(first+rest,key=lambda r:r['issue']),planned=len(days),first_verified=valid,expanded=extend,
              projected_body_bytes=int(projected),new_body_bytes=cache.received,elapsed=perf_counter()-start)
    write_json(OUT/'V69_WIND_MANIFEST.json',data)
    print(json.dumps({k:v for k,v in data.items() if k!='receipts'}|{'verified':sum(r['status']=='VERIFIED' for r in data['receipts'])}),flush=True)


def observed():
    spec=scope(); cache=BoundedCache(CACHE/'observed_weather',spec['budget']['observed_weather_bytes'],timeout=25); start=perf_counter()
    station='03865099999'; url=isd_query(station,'2021-01-01','2021-12-31')
    try:
        body,r=cache.get(url,2_700_000,request_class='v69_noncausal_observed_wind')
        values,place,raw=isd_parse(body,station,2021)
        report=dict(status='VERIFIED',station=station,location=place,hours=len(values),reports=raw,sha256=r['sha256'],url=url)
    except (ValueError,OSError) as exc:
        report=dict(status='UNAVAILABLE',station=station,error=str(exc)[:200])
    report.update(new_body_bytes=cache.received,elapsed=perf_counter()-start)
    write_json(OUT/'V69_OBSERVED_WIND_MANIFEST.json',report); print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('source',choices=('monitor','wind','observed')); mode=parser.parse_args().source
    if mode=='monitor':
        start=perf_counter(); _,rows,n=monitor(True); out=dict(receipts=rows,new_body_bytes=n,elapsed=perf_counter()-start)
        write_json(OUT/'V69_MONITOR_MANIFEST.json',out); print(json.dumps(dict(receipts=len(rows),bytes=n,elapsed=out['elapsed'])))
    elif mode=='wind': wind()
    else: observed()
