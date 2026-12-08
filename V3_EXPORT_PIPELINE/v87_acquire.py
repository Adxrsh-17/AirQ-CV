"""Collect bounded public metadata and HRRR messages with pinned receipts."""

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from xml.etree import ElementTree as ET

import requests

from .contract import ROOT
from .v76_ads import atomically, sealed_scope
from .v76_qualification import checked_asset
from .v80_acquire import Budget, field_bounds, retain, send
from .v85_l2 import MEEO
from .v86_acquire import load

OUT = ROOT/'experiments/AIRQ_ASTRA_V8_7_COVERAGE_20261207'
CDSE = 'https://catalogue.dataspace.copernicus.eu/odata/v1/Products'
HRRR = 'https://noaa-hrrr-bdp-pds.s3.amazonaws.com/'
PRODUCT = {'NO2':'L2__NO2___','CO':'L2__CO____','SO2':'L2__SO2___'}
TRACK_HOSTS = {
    'monitors': {'aqs.epa.gov'},
    'weather': {urlsplit(HRRR).hostname},
    'satellite': {urlsplit(CDSE).hostname,urlsplit(MEEO).hostname},
    'profile': {urlsplit(HRRR).hostname},
    'profile_lower': {urlsplit(HRRR).hostname},
}


def private():
    p=Path(os.environ['LOCALAPPDATA'])/'AirQAstra/V8-7-Private'
    p.mkdir(parents=True,exist_ok=True)
    if p.resolve()!=p or p.is_relative_to(ROOT) or 'onedrive' in str(p).casefold():
        raise ValueError('Unsynced local store required')
    return p


class Fetch:
    def __init__(self,track,scope_file='V87_SOURCES_SCOPE.json'):
        self.track=track
        self.scope,pin=sealed_scope(OUT/scope_file)
        self.store=private()
        self.budget=Budget(self.store/f'{track}.sqlite3',self.scope,pin)
        self.session=requests.Session()
        self.session.auth=lambda req:req

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.session.close()
        atomically(OUT/f'V87_{self.track.upper()}_LEDGER.json',self.budget.records())

    def get(self,key,url,cap,method='GET',headers=None):
        uri=urlsplit(url)
        if uri.scheme!='https' or uri.hostname not in TRACK_HOSTS[self.track] or uri.username or uri.password:
            raise ValueError('Request authority outside track')
        note_path=OUT/f'V87_{key.upper()}_RECEIPT.json'
        if note_path.exists():
            p=load(note_path)
            if (p['url'],p['method'],p['scope_sha256'])!=(url,method,self.budget.pin):
                raise ValueError('Previously pinned request differs')
            return p,checked_asset(self.store,p).read_bytes() if 'file' in p else b''
        past=self.budget.records()
        used=sum(r['bytes'] or 0 for r in past)
        age=(datetime.now(UTC)-datetime.fromisoformat(past[0]['start'])).total_seconds() if past else 0
        limit=self.scope.get(f'{self.track}_budget_max_bytes',1500000)
        if (any(not r['end'] or r['purpose']==key for r in past) or
                len(past)>=self.scope['request_limit_by_track'][self.track] or used>=limit-1 or age+52>=self.scope['max_wall_seconds']):
            raise ValueError('Registered request, byte or wall limit reached')
        try:
            meta,body=send(self.session,self.budget,self.track,method,url,key,min(cap,limit-1-used),headers)
        except (requests.RequestException,OSError,ValueError) as exc:
            failed=self.budget.records()[-1]
            meta,body=dict(code=failed['status'],bytes=failed['bytes'],failure=type(exc).__name__),b''
        if body:
            meta=retain(body,self.store/f'{key}.payload',meta)
        meta.update(url=url,method=method,scope_sha256=self.budget.pin)
        atomically(note_path,meta)
        return meta,body


def satellite_url(gas,lower,upper,scope):
    w,s,e,n=scope['chennai_domain']
    polygon=f'POLYGON (({w} {s},{e} {s},{e} {n},{w} {n},{w} {s}))'
    filt=(f"Collection/Name eq 'SENTINEL-5P' and startswith(Name,'S5P_OFFL_{PRODUCT[gas]}') "
          f"and ContentDate/Start ge {lower}T00:00:00Z and ContentDate/Start lt {upper}T00:00:00Z "
          f"and OData.CSC.Intersects(area=geography'SRID=4326;{polygon}')")
    return CDSE+'?'+urlencode({'$filter':filt,'$top':500,'$orderby':'ContentDate/Start asc',
        '$select':'Id,Name,ContentDate,ContentLength,PublicationDate,GeoFootprint,Online'})


def satellite():
    cds={}
    meeo=[]
    with Fetch('satellite') as a:
        year=a.scope['chennai_development_year']
        if year!=2023:
            raise ValueError('Only the registered unprotected development year')
        starts=[f'{year}-{m:02d}-01' for m in a.scope['chennai_partition_months']]+[f'{year+1}-01-01']
        for gas in PRODUCT:
            for lower,upper in zip(starts[:-1],starts[1:]):
                key=f'cdse_{gas}_{lower[5:7]}'
                note,body=a.get(key,satellite_url(gas,lower,upper,a.scope),1900000)
                if note['code']==200:
                    packet=json.loads(body)
                    cds[key]=dict(complete='@odata.nextLink' not in packet,rows=packet['value'])
                else:
                    cds[key]=dict(complete=False,rows=[],reason=note['code'])
        prefix=f'OFFL/{PRODUCT["SO2"]}/{year}/'
        token=None
        for page in range(a.scope['max_meeo_pages']):
            params={'list-type':'2','max-keys':'1000','prefix':prefix}
            if token:
                params['continuation-token']=token
            note,data=a.get(f'meeo_so2_{page:02d}',MEEO+'?'+urlencode(params),620000)
            if note['code']!=200:
                break
            xml=ET.fromstring(data)
            fields=lambda label:[n.text for n in xml.iter() if n.tag.rsplit('}',1)[-1]==label]
            names=fields('Key')
            if any(not name.startswith(prefix) for name in names):
                raise ValueError('MEEO listed a product outside the registered source')
            meeo.extend(names)
            if fields('IsTruncated')==['false']:
                token=None
                break
            tokens=fields('NextContinuationToken')
            if len(tokens)!=1 or tokens[0]==token:
                raise ValueError('MEEO continuation differs')
            token=tokens[0]
        atomically(OUT/'V87_SATELLITE_INDEX.json',dict(cdse=cds,meeo_so2_keys=meeo,
            meeo_complete=bool(meeo) and token is None,protected_targets_accessed=False))
    return len(meeo),len(cds)


def monitors():
    with Fetch('monitors') as a:
        for state in a.scope['monitor_states']:
            y=a.scope['industrial_reference_year']
            url='https://aqs.epa.gov/data/api/monitors/byState?'+urlencode(dict(
                email='test@aqs.api',key='test',param='42401',state=state,bdate=f'{y}0101',edate=f'{y}1231'))
            a.get(f'monitors_{state}',url,340000)
    return len(a.budget.records())


def weather():
    shortlist=[]
    with Fetch('weather') as a:
        for day,hour,lead in a.scope['weather_cases']:
            route=HRRR+f'hrrr.{day}/conus/hrrr.t{hour}z.'
            key=day+'_'+hour
            url=route+f'wrfsfcf{lead:02d}.grib2'
            native=route+f'wrfnatf{lead:02d}.grib2'
            nh,nb=a.get('native_index_'+key,native+'.idx',180000)
            rows=nb.decode('ascii').splitlines() if nh['code']==200 else []
            head,_=a.get('head_'+key,url,0,method='HEAD')
            index,body=a.get('index_'+key,url+'.idx',150000)
            row=dict(key=key,occurrence=day,cycle_hour=hour,lead=lead,native_index_http=nh['code'],
                     surface_index_http=index['code'],native_hybrid_entries=sum('hybrid' in r for r in rows),
                     native_wind_height_temperature_entries=sum(any(f':{k}:' in r for k in ('UGRD','VGRD','HGT','TMP','PRES'))
                                                            and 'hybrid' in r for r in rows),messages=[])
            shortlist.append(row)
            if head['code']!=200 or index['code']!=200:
                continue
            for i, pair in enumerate(a.scope['weather_fields']):
                try:
                    _,_,lo,hi=next(field_bounds(body,[pair],lead,int(head['length'])))
                    size=hi-lo+1
                    remaining=a.scope['weather_budget_max_bytes']-sum(x['bytes'] or 0 for x in a.budget.records())
                    ident=f'hrrr_{key}_{i:02d}'
                    if size>remaining-1 and not (OUT/f'V87_{ident.upper()}_RECEIPT.json').exists():
                        raise ValueError('Exact message would exceed remaining byte budget')
                    receipt,_=a.get(ident,url,size,headers={'Range':f'bytes={lo}-{hi}','If-Match':head['etag'],
                                                           'Accept-Encoding':'identity'})
                    exact=(receipt['code']==206 and receipt.get('etag')==head['etag'] and receipt['bytes']==size
                           and receipt.get('range')==f'bytes {lo}-{hi}/{head["length"]}')
                    row['messages'].append(dict(field=pair,receipt=ident,exact=exact,message_bytes=size))
                except ValueError as exc:
                    row['messages'].append(dict(field=pair,exact=False,reason=str(exc)))
        atomically(OUT/'V87_HRRR_INDEX.json',shortlist)
    return shortlist


if __name__=='__main__':
    modes={'satellite':satellite,'monitors':monitors,'weather':weather}
    parser=argparse.ArgumentParser()
    parser.add_argument('track',choices=modes)
    print(json.dumps(modes[parser.parse_args().track]()))
