"""Bounded pre-2022 monitoring and vintage-checked transport inputs."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
import json
from time import perf_counter

import numpy as np
from rasterio.io import MemoryFile

from .contract import ROOT, digest
from .v3d_gfs_source import NODD, object_prefix
from .v6_observation_evidence import PM
from .v6_recovery_sources import eligible, forecast_index, forecast_range
from .v6_surface_pilot import write_json
from .v6_surface_sources import BoundedCache, HOUR, grib_ranges, s3_listing
from .v6_uk_acquire import config
from .v6_uk_benchmark import read_defra_pm25
from .v67_short import CACHE as PREVIOUS_CACHE

OUT=ROOT/'experiments/AIRQ_ASTRA_V6_8_AUDIT_FOLLOWUP_20261202'
CACHE=PREVIOUS_CACHE.parent/'V6-8-Audit-Followup-20261202'
PROTOCOL=OUT/'V68_PROTOCOL.json'


def scope():
    if digest(PROTOCOL)!=PROTOCOL.with_suffix('.sha256').read_text('ascii').strip():
        raise ValueError('V6.8 pre-registration seal changed')
    return json.loads(PROTOCOL.read_bytes())


def monitor_inputs(network=False):
    spec=scope()['fresh_uk']; sites={s['id']:s for s in config()['sites']}
    cache=BoundedCache(CACHE/'aurn',spec['max_monitor_bytes'],timeout=16)

    def load(task):
        site,year=task; url=f'https://uk-air.defra.gov.uk/datastore/data_files/site_data/{site}_{year}.csv?v=1'
        if not network and not any(r['url']==url and not r['error'] for r in cache.attempts):
            raise ValueError('Registered monitoring body was not retrieved')
        body,receipt=cache.get(url,2_400_000,request_class='v68_ratified_development')
        first,last=(datetime(y,1,1,tzinfo=UTC) for y in (year,year+1))
        ends={first+i*HOUR for i in range(1,int((last-first)/HOUR)+1)}
        (values,_,_),_,clock=read_defra_pm25(body,sites[site],ends)
        accepted={t:v[PM] for t,v in values.items() if PM in v}
        return site,accepted,dict(site=site,year=year,hours=len(accepted),sha256=receipt['sha256'],url=url,clock=clock)

    data={s:{} for s in spec['sites']}; receipts=[]
    with ThreadPoolExecutor(4) as pool:
        for site,values,receipt in pool.map(load,[(s,y) for s in spec['sites'] for y in (2020,2021)]):
            data[site].update(values); receipts.append(receipt)
    return data,receipts,cache.received


def decode(body,sites,cycle,lead):
    with MemoryFile(body,ext='.grib2') as f, f.open() as grid:
        tags=grid.tags(1)
        exact=(int(tags['GRIB_REF_TIME'].split()[0])==int(cycle.timestamp()) and
               int(tags['GRIB_VALID_TIME'].split()[0])==int((cycle+lead*HOUR).timestamp()))
        if not (exact and grid.count==1 and np.allclose(grid.res,(.25,.25)) and grid.crs.is_geographic and tags['GRIB_UNIT'].strip('[]')=='m/s'):
            raise ValueError('Wind GRIB time, unit or grid changed')
        points=[(s['lon'],s['lat']) for s in sites]
        if any(not(grid.bounds.left<=x<=grid.bounds.right and grid.bounds.bottom<=y<=grid.bounds.top) for x,y in points):
            raise ValueError('Forecast grid lacks station support')
        data=[float(v[0]) for v in grid.sample(points)]
        if not all(np.isfinite(data)) or any(abs(x)>100 for x in data):
            raise ValueError('Wind values outside eligible physical support')
        return dict(zip((s['id'] for s in sites),data,strict=True))


def wind_issue(cache,day,sites,nodes):
    issue=datetime.fromisoformat(day).replace(tzinfo=UTC); cycle=issue-6*HOUR; prefix=object_prefix(cycle)
    weather,receipt={},{}
    try:
        assets,metadata=s3_listing(cache,NODD,prefix,180)
        for lead in nodes:
            key=f'{prefix}{lead:03d}'; url=NODD+key
            resource,index=eligible(cycle,issue-timedelta(minutes=15),assets,key)
            timing=dict(original_modified=resource['last_modified'].isoformat(),index_modified=index['last_modified'].isoformat())
            idx,r=forecast_index(cache,url,index,135000)
            parts={}; features={}
            for name,a,b in grib_ranges(idx,cycle,lead,{'u':['UGRD','10 m above ground'],'v':['VGRD','10 m above ground']},resource['size']):
                blob,pr=forecast_range(cache,url,resource,a,b,'v68_wind_trajectory',3_000_000)
                parts[name]=dict(sha=pr['sha256'],range=[a,b]); features[name]=decode(blob,sites,cycle,lead)
            text=idx.decode('ascii')
            weather[str(lead)]=features
            receipt[str(lead)]=dict(**timing,url=url,etag=resource['etag'],index_etag=index['etag'],index_sha=r['sha256'],fields=parts,
                                    pblh_inventory=':HPBL:surface:' in text,precip_rate_inventory=':PRATE:surface:' in text)
        return dict(issue=issue.isoformat(),cycle=cycle.isoformat(),status='VERIFIED',inventory_sha=metadata['sha256'],nodes=weather,receipts=receipt)
    except (ValueError,KeyError,OSError) as exc:
        return dict(issue=issue.isoformat(),cycle=cycle.isoformat(),status='PARTIAL_OR_UNAVAILABLE',nodes=weather,receipts=receipt,error=str(exc)[:250])


def acquire(which):
    spec=scope(); start=perf_counter()
    if which=='monitor':
        _,receipts,nbytes=monitor_inputs(network=True)
    else:
        cfg=spec['transport']; sites=config()['sites']; cache=BoundedCache(CACHE/'wind',90_000_000,timeout=13)
        dates=cfg['issues']
        if which=='wind_recovery':
            supplement=OUT/'V68_TRANSPORT_AVAILABILITY_SUPPLEMENT.json'
            if digest(supplement)!=supplement.with_suffix('.sha256').read_text('ascii').strip():
                raise ValueError('Transport availability supplement seal changed')
            dates=json.loads(supplement.read_bytes())['issues']
            if not set(dates)<=set(cfg['issues']): raise ValueError('Issue schedule expanded')
        first,*rest=dates; receipts=[wind_issue(cache,first,sites,cfg['wind_nodes'])]
        if receipts[0]['status']=='VERIFIED':
            with ThreadPoolExecutor(3) as pool:
                receipts.extend(pool.map(lambda d:wind_issue(cache,d,sites,cfg['wind_nodes']),rest))
        nbytes=cache.received
    result=dict(wall_seconds=perf_counter()-start,bytes=nbytes,receipts=receipts)
    write_json(OUT/f'V68_{which.upper()}_RECEIPTS.json',result)
    print(json.dumps(dict(source=which,seconds=result['wall_seconds'],bytes=nbytes,receipts=len(receipts),statuses=[r.get('status','accepted') for r in receipts])),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',choices=('monitor','wind','wind_recovery'))
    acquire(parser.parse_args().source)
