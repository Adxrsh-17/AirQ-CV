"""Bounded source metadata and CUPI-G multi-campaign coverage checks."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
import io
import json
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

from .contract import digest
from .v3d_gfs_source import NODD, object_prefix
from .v6_cupig_audit import finite_hour_ends
from .v6_observation_evidence import cache_index
from .v6_recovery_sources import CACHE as V64_CACHE, GEFS, eligible
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import BoundedCache, HOUR, s3_listing
from .v6_uk_acquire import CACHE as V63_CACHE, retry_transport, transient_get
from .v65_common import CACHE, OUT, scope

ADS='https://ads.atmosphere.copernicus.eu'
REG='cams-europe-air-quality-forecasts'
MOS='cams-europe-air-quality-forecasts-optimised-at-observation-sites'
GLOBAL='cams-global-atmospheric-composition-forecasts'


def metadata():
    cache=BoundedCache(CACHE/'source_metadata',3_000_000,timeout=8)
    checks=[]
    def probe(label,url,limit,options=None):
        options=options or {}
        out=dict(label=label,url=url,local_sha256='',http_status=None,bytes=0,detail='')
        try:
            data, receipt=transient_get(cache,url,limit,**options)
            out.update(local_sha256=receipt['sha256'],http_status=receipt['http_status'],bytes=len(data))
        except (ValueError,OSError) as e:
            out['detail']=re.sub(r'Bearer\s+\S+','[removed]',str(e))[:220]
            data=None
        checks.append(out)
        return data,out
    for name in (REG,MOS,GLOBAL):
        raw,out=probe(name,ADS+'/api/catalogue/v1/collections/'+name,40_000)
        if raw:
            meta=json.loads(raw)
            out.update(extent=meta.get('extent'),license=meta.get('license'))
    for name in (REG,MOS):
        raw,out=probe(name+'-process',ADS+'/api/retrieve/v1/processes/'+name,300_000)
        if raw:
            node=json.loads(raw)
            text=raw.decode('utf-8').lower()
            out.update(overlaps_uk_name=any(s in text for s in ('united_kingdom','united kingdom','great_britain')),keys=list(node))
    probe('public-primary-xkdr-exporter','https://raw.githubusercontent.com/xKDR/Air-Quality-Database/main/exporter/export_parquet.py',120_000)
    probe('public-xkdr-api-documentation','https://raw.githubusercontent.com/xKDR/Air-Quality-Database/main/docs/PUBLIC_API.md',80_000)
    headers=next(r['request_headers'] for p,r in cache_index(V64_CACHE/'princeton_reference').values() if r['request_class']=='princeton_xkdr_metadata')
    raw,out=probe('xkdr-2022-bulk-prefix','https://airquality.xkdr.org/v1/files/v1/measurements/year=2022/month=01/data.parquet',28_000,
                  dict(headers=dict(headers,Range='bytes=0-3'),method='HEAD'))
    probe('geos-cf-v2-zarr-metadata','https://smce-geos-cf-public.s3.amazonaws.com/geos-cf-v2-fcst-latest.zarr/.zmetadata',250_000)
    write_json(OUT/'FORECAST_AND_XKDR_SOURCE_PROBES.json',dict(probes=checks,logged_bytes=cache.received,tried_ads_fitting=False,
        local_ads_config_present=(Path.home()/'.cdsapirc').is_file()))


def campaign_archive(cache,year):
    if year==2022:
        old=V63_CACHE/'india_alternative'
        expected='f29bbbecb99cb2a9bb0a4bc95fdc8be4f97d2dc907342003e8d8657de0739b13'
        file,receipt=cache_index(old)[expected]
        if digest(file)!=expected:
            raise ValueError('Original archive changed')
        return file.read_bytes(),receipt
    if year!=2023:
        raise ValueError('Campaign outcome access is limited to 2022 and 2023')
    return transient_get(cache,'https://aakash-rihn.org/en/wp-content/uploads/2025/01/1H_20230901_20231130.zip',5_000_000,request_class='cupig_noncommercial_2023_feasibility')


def cupig():
    start=perf_counter()
    spec=scope()['cupig']
    cache=BoundedCache(CACHE/'cupig',spec['budget_bytes'],timeout=15)
    coverage=[]; sites_by_year={}; archive_receipts=[]; requested=[]
    for y in (2022,2023):
        body,receipt=campaign_archive(cache,y)
        daily=[datetime(y,m,d,0,30,tzinfo=UTC) for m in spec['months'] for d in range(3,26)]
        allowed={i+j*HOUR for i in daily for j in range(1,73)}
        counts=Counter(); sites=set(); supported_dates=set()
        for m in spec['months']:
            for d in (8,20):
                requested.append(datetime(y,m,d,0,30,tzinfo=UTC))
        with ZipFile(io.BytesIO(body)) as z:
            for f in z.namelist():
                if '/._' in f or not f.endswith('.csv'):
                    continue
                member=Path(f).stem.removeprefix('CUPIG_')
                if member in sites:
                    raise ValueError('CUPI-G station member repeated')
                sites.add(member)
                good,total=finite_hour_ends(z.read(f),allowed)
                for i in daily:
                    for h in (24,48,72):
                        matched=sum(i+(h-k)*HOUR in good for k in range(24))>=18
                        if matched:
                            supported_dates.add(i)
                            counts[i.month]+=1
                        coverage.append(dict(year=y,site=member,month=i.month,issue=i.isoformat(),lead_hours=h,observation_mask=int(matched)))
        sites_by_year[y]=sites
        archive_receipts.append(dict(year=y,sha256=receipt['sha256'],bytes=len(body),series=len(sites),
            scheduled_origins=len(daily),daily_origins_with_support=len(supported_dates),
            any_support_3day_origins=sum((t.day-3)%3==0 for t in supported_dates),
            supported_by_month=dict(counts),eligible_observation_windows=sum(counts.values())))
    lists=BoundedCache(CACHE/'cupig_inventory',3_000_000,timeout=12)

    def listing_probe(i):
        cycle=i.replace(minute=0)-6*HOUR
        cutoff=i-timedelta(minutes=15)
        p=f'gefs.{cycle:%Y%m%d}/18/chem/pgrb2ap25/gefs.chem.t18z.a2d_0p25.f'
        g=object_prefix(cycle)
        row=dict(issue=i.isoformat(),gefs_catalogue_sha='',gfs_catalogue_sha='',gefs_available=False,gfs_available=False,detail='')
        try:
            a,ar=retry_transport(lists,lambda:s3_listing(lists,GEFS,p,90))
            b,br=retry_transport(lists,lambda:s3_listing(lists,NODD,g,180))
            row.update(gefs_catalogue_sha=ar['sha256'],gfs_catalogue_sha=br['sha256'])
            for k in range(6,85,6):
                eligible(cycle,cutoff,a,f'{p}{k:03d}.grib2')
            row['gefs_available']=True
            for k in (18,42,66):
                eligible(cycle,cutoff,b,f'{g}{k:03d}')
            row['gfs_available']=True
        except (KeyError,ValueError,OSError) as e:
            row['detail']=str(e)[:250]
        return row

    with ThreadPoolExecutor(6) as pool:
        diagnostics=list(pool.map(listing_probe,requested))
    write_csv(OUT/'CUPIG_EXPANDED_OBSERVATION_MASKS.csv',coverage)
    write_csv(OUT/'CUPIG_EXPANDED_INVENTORIES.csv',diagnostics)
    result=dict(campaigns=archive_receipts,shared_site_code_candidates=len(sites_by_year[2022]&sites_by_year[2023]),
        confirmed_year_specific_grid_crosswalk=False,scored_rows=0,all_source_inventory_probes=sum(r['gefs_available'] and r['gfs_available'] for r in diagnostics),
        total_probes=len(diagnostics),new_archive_bytes=cache.received,inventory_bytes=lists.received,
        campaign_2024_payload_access=False,wall_seconds=perf_counter()-start)
    write_json(OUT/'CUPIG_EXPANDED_EXECUTION.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    metadata()
    cupig()
