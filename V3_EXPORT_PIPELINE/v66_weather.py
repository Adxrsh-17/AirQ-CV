"""Resample original chemistry and acquire only the registered GFS snapshots."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
from math import isfinite
from time import perf_counter

import numpy as np
from rasterio.io import MemoryFile

from .contract import digest, utc
from .v3d_gfs_source import NODD, object_prefix
from .v6_observation_evidence import cache_index
from .v6_recovery_cupig import FIELDS
from .v6_recovery_sources import CACHE as V64_CACHE, OUT as V64, eligible, forecast_index, forecast_range
from .v6_surface_gefs import decode_sample
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import BoundedCache, HOUR, grib_ranges, s3_listing
from .v6_uk_acquire import OUT as V63, config, daily_gefs, retry_transport
from .v6_uk_benchmark import records
from .v66_common import CACHE, HOURS, OUT, PROTOCOL, calendar, scope


def read(path):
    return json.loads(path.read_bytes())


def issued_before(issue, part):
    boundary=issue-timedelta(minutes=15)
    return max(utc(part['original_modified']),utc(part['index_modified']))<=boundary


def chemistry(stations):
    points={}; receipts=[]
    for row in read(V64/'UK_ADDED_FORECAST_RECEIPTS.json'):
        issue=utc(row['issue_utc']); points[issue]=row['values']
        receipts.append(dict(issue=issue.isoformat(),product='UK sealed v6.4 GEFS',cycle_sha=row['catalogue_sha256']))
    local=cache_index(V64_CACHE/'cupig_gefs')
    for row in read(V64/'CUPIG_GEFS_RECEIPTS.json'):
        if 'error' in row:
            continue
        issue=utc(row['issue_utc']).replace(minute=0); cycle=utc(row['cycle_utc'])
        parts={str(k):row['parts'][str(k)] for k in range(6,79,6)}
        if issue in points or not all(issued_before(issue,p) for p in parts.values()):
            continue
        sub={}
        for k,part in parts.items():
            path,r=local[part['message_sha256']]
            if digest(path)!=r['sha256']:
                raise ValueError('Reused forecast hash changed')
            sub[k],_=decode_sample(path.read_bytes(),stations,cycle,int(k))
        points[issue]=sub
        receipts.append(dict(issue=issue.isoformat(),product='Original geometry-independent CUPI-G GEFS message',cycle_sha=row['catalogue_sha256']))
    result={(i,s['id'],h):daily_gefs([fields[str(k)][s['id']] for k in range(h-18,h+7,6)])
            for i,fields in points.items() for s in stations for h in HOURS}
    verify_dates=set(calendar([2023],range(1,13),4,6))
    verify_dates={t for t in verify_dates if t.day in (4,6)}
    # V6.3 source issue receipts contain forecast fields independently of label availability.
    for row in read(V63/'uk_full_issue_receipts.json'):
        issue=utc(row['issue_utc'])
        if issue not in verify_dates or row['status']!='VERIFIED_COMPLETE':
            continue
        for s,points in row['points'].items():
            for h,v in points.items():
                result[issue,s,int(h)]=float(v)
        receipts.append(dict(issue=issue.isoformat(),product='UK sealed v6.3 GEFS',cycle_sha=row['inventory_sha256']))
    return result,receipts


def sample_message(body, stations, cycle, variable):
    with MemoryFile(body,ext='.grib2') as mem, mem.open() as field:
        tags=field.tags(1); unit=tags['GRIB_UNIT'].strip('[]')
        acceptable={'u':{'m/s','m s-1'},'v':{'m/s','m s-1'},'pblh':{'m','gpm'},
                    'rain':{'kg/(m^2 s)','kg/(m^2*s)','kg/m^2/s','kg m-2 s-1','kg/(m² s)'}}
        if (field.count!=1 or not np.allclose(field.res,[.25,.25]) or
            int(tags['GRIB_REF_TIME'].split()[0])!=int(cycle.timestamp()) or
            int(tags['GRIB_VALID_TIME'].split()[0])!=int((cycle+18*HOUR).timestamp()) or unit not in acceptable[variable]):
            raise ValueError('Decoded GFS grid, steps or physical units differ')
        points={s['id']:float(v[0]) for s,v in zip(stations,field.sample([(s['lon'],s['lat']) for s in stations]),strict=True)}
        if any(not isfinite(x) or (variable in ('rain','pblh') and x<0) for x in points.values()):
            raise ValueError('Invalid GFS point sample')
        return points,unit


def weather(cache,issue,stations):
    sealed=digest(PROTOCOL)
    path=CACHE/'weather_issues'/f'{issue:%Y-%m-%d}.json'
    if path.is_file():
        body=read(path)
        if body['protocol_sha']!=sealed:
            raise ValueError('GFS receipt from another scope')
        return body
    cycle=issue-6*HOUR; prefix=object_prefix(cycle)
    inventory, receipt=retry_transport(cache,lambda:s3_listing(cache,NODD,prefix,180))
    key=f'{prefix}018'
    obj,idx=eligible(cycle,issue-timedelta(minutes=15),inventory,key)
    index,look=forecast_index(cache,NODD+key,idx,135_000)
    selected=list(grib_ranges(index,cycle,18,FIELDS,obj['size']))
    try:
        selected+=list(grib_ranges(index,cycle,18,{'rain':['PRATE','surface']},obj['size']))
    except ValueError:
        pass
    sample={s['id']:{} for s in stations}; manifest={}; warning=''
    for name,a,b in selected:
        try:
            raw,received=forecast_range(cache,NODD+key,obj,a,b,'v66_gfs_f018',5_000_000)
            vals,unit=sample_message(raw,stations,cycle,name)
        except (OSError,ValueError,KeyError) as e:
            if name!='rain':
                raise
            warning=str(e)[:180]
            continue
        for site,value in vals.items():
            sample[site][name]=value
        manifest[name]=dict(sha256=received['sha256'],unit=unit,byte_range=[a,b])
    row=dict(issue=issue.isoformat(),cycle=cycle.isoformat(),protocol_sha=sealed,
        catalogue_sha256=receipt['sha256'],catalogue_url=receipt['url'],index_sha256=look['sha256'],
        url=NODD+key,last_modified=obj['last_modified'].isoformat(),idx_modified=idx['last_modified'].isoformat(),
        etag=obj['etag'],index_etag=idx['etag'],fields=manifest,values=sample,rain_warning=warning)
    path.parent.mkdir(parents=True,exist_ok=True)
    write_json(path,row)
    return row


def run():
    spec=scope(); start=perf_counter(); sites=config()['sites']
    values,receipts=chemistry(sites)
    write_csv(OUT/'UK_HYBRID_CHEMISTRY_RECEIPTS.csv',receipts)
    write_csv(OUT/'UK_HYBRID_CHEMISTRY_POINTS.csv',[dict(issue=i.isoformat(),site=s,lead=h,raw_gefs=v) for (i,s,h),v in sorted(values.items())])
    cache=BoundedCache(CACHE/'gfs',spec['physics']['weather_byte_budget'],timeout=16)
    def collect(issue):
        try:
            return weather(cache,issue,sites)
        except (OSError,ValueError,KeyError) as exc:
            return dict(issue=issue.isoformat(),error=str(exc)[:260])
    with ThreadPoolExecutor(10) as pool:
        results=list(pool.map(collect,sorted({i for i,_,_ in values})))
    write_json(OUT/'UK_ISSUED_WEATHER_RECEIPTS.json',results)
    info=dict(requested=len(results),valid_core=sum('fields' in r for r in results),
        rain_available=sum('rain' in r.get('fields',{}) for r in results),
        logged_body_bytes=cache.received,wall_seconds=perf_counter()-start,chemistry_bytes=0)
    write_json(OUT/'UK_HYBRID_ACQUISITION.json',info)
    print(json.dumps(info),flush=True)


if __name__=='__main__':
    run()
