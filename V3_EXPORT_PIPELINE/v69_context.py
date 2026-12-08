"""Inventory and bounded descriptive mixing and surface rain checks on reused issues."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import json
from time import perf_counter

import numpy as np
from rasterio.io import MemoryFile

from .contract import utc
from .v3d_gfs_source import NODD, object_prefix
from .v6_recovery_sources import eligible, forecast_index, forecast_range
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import BoundedCache, HOUR, grib_ranges, s3_listing
from .v69_sources import CACHE, EARLIER_CACHE, OUT, scope, sites
from .v69_verify import unzip


def read_points(body,role,cycle,stations):
    with MemoryFile(body,ext='.grib2') as m, m.open() as g:
        tags=g.tags(1)
        if (g.count!=1 or not np.allclose(g.res,[.25,.25]) or not g.crs.is_geographic or
            int(tags['GRIB_REF_TIME'].split()[0])!=int(cycle.timestamp()) or
            int(tags['GRIB_VALID_TIME'].split()[0])!=int((cycle+12*HOUR).timestamp())):
            raise ValueError('Context geometry or time changed')
        unit=tags['GRIB_UNIT'].strip('[]')
        if role=='mixing' and unit not in ('m','gpm') or role=='rain' and unit not in ('kg/(m^2 s)','kg/(m^2*s)','kg/m^2/s','kg m-2 s-1','kg/(m² s)'):
            raise ValueError('Unverified forecast mixing or precipitation unit')
        points=[float(x[0]) for x in g.sample([(p['lon'],p['lat']) for p in stations])]
        if not all(np.isfinite(points)) or min(points)<0: raise ValueError('Invalid context point')
        return dict(zip((t['id'] for t in stations),points,strict=True)),unit


def run():
    start=perf_counter(); spec=scope(); proof=json.loads((OUT/'V69_WIND_MANIFEST.json').read_bytes()); stations=sites()
    preferred=BoundedCache(EARLIER_CACHE/'wind',0,timeout=6); cache=BoundedCache(CACHE/'context',22_000_000,timeout=16)
    catalog=[r for r in proof['receipts'] if r['status']=='VERIFIED' and r['reused_original']]
    def task(row):
        issue,cycle=map(utc,(row['issue'],row['cycle'])); prefix=object_prefix(cycle); key=prefix+'012'
        details={}
        try:
            inventory,_=s3_listing(preferred,NODD,prefix,180); obj,idx=eligible(cycle,issue-timedelta(minutes=15),inventory,key)
            body,index=forecast_index(preferred,NODD+key,idx,135000)
            fields=grib_ranges(body,cycle,12,{'mixing':['HPBL','surface'],'rain':['PRATE','surface']},obj['size'])
            for name,a,b in fields:
                raw,p=forecast_range(cache,NODD+key,obj,a,b,'v69_regime_metadata_sensitivity',3_000_000); values,unit=read_points(raw,name,cycle,stations)
                details[name]=dict(points=values,unit=unit,sha256=p['sha256'],index_sha=index['sha256'],bytes=len(raw),offsets=[a,b])
            return dict(issue=row['issue'],status='VERIFIED',fields=details)
        except (ValueError,KeyError,OSError) as exc:
            return dict(issue=row['issue'],status='UNAVAILABLE',fields=details,error=str(exc)[:250])
    with ThreadPoolExecutor(3) as pool: receipts=list(pool.map(task,catalog))
    exists={r['issue']:r for r in receipts if r['status']=='VERIFIED'}; view=[]
    for r in unzip('TRANSPORT_PREDICTIONS'):
        if r['lead']!='6' or r['issue'] not in exists: continue
        fields=exists[r['issue']]['fields']; s=r['site']; p=fields['mixing']['points'][s]; mm=3600*fields['rain']['points'][s]
        view.append(dict(site=s,issue=r['issue'],mixing_depth_m=p,instant_rain_mm_h=mm,shallow=p<500,wet=mm>.1,
                         ar_peer_error=float(r['ar_peer'])-float(r['y']),directed_edge=int(r['directed_edges'])>0))
    if view: write_csv(OUT/'V69_TRANSPORT_CONTEXT_ROWS.csv',view)
    report=dict(seconds=perf_counter()-start,new_body_bytes=cache.received,verified=len(exists),subset_cases=len(view),receipts=receipts)
    write_json(OUT/'V69_TRANSPORT_CONTEXT_MANIFEST.json',report); print(json.dumps({k:v for k,v in report.items() if k!='receipts'}),flush=True)


if __name__=='__main__': run()
