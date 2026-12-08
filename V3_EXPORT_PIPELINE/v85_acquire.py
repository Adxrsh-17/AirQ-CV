"""Budgeted V8.5 official source retrieval with separate stores and append-only ledgers."""

import argparse
from datetime import UTC,datetime,timedelta
import json
import os
from pathlib import Path
from urllib.parse import urlencode,urlsplit

import requests

from .contract import ROOT
from .v76_ads import atomically,sealed_scope
from .v76_qualification import checked_asset
from .v80_acquire import Budget,retain,send

OUT=ROOT/'experiments/AIRQ_ASTRA_V8_5_RECEPTORS_AND_L2_20261206'
HOSTS={'aqs.epa.gov','api.epa.gov','catalogue.dataspace.copernicus.eu','download.dataspace.copernicus.eu',
       'eodata.dataspace.copernicus.eu','data.ceda.ac.uk','dap.ceda.ac.uk','opendap.ceda.ac.uk',
       'meeo-s5p.s3.eu-central-1.amazonaws.com','cmr.earthdata.nasa.gov','tropomi.gesdisc.eosdis.nasa.gov',
       'data.gesdisc.earthdata.nasa.gov','data-portal.s5p-pal.com','www.ospo.noaa.gov',
       'satepsanone.nesdis.noaa.gov','noaa-hrrr-bdp-pds.s3.amazonaws.com'}


def private():
    p=Path(os.environ['LOCALAPPDATA'])/'AirQAstra/V8-5-Private'
    if not p.is_dir() or p.resolve()!=p or p.is_relative_to(ROOT) or 'onedrive' in str(p).casefold():
        raise ValueError('Approved unsynced path required')
    return p


def state(name):
    scope,pin=sealed_scope(OUT/f'V85_{name.upper()}_SCOPE.json')
    return scope,Budget(private()/f'{name}_attempts.sqlite3',scope,pin)


def call(session,scope,budget,key,url,cap=450000,method='GET',headers=None):
    parts=urlsplit(url)
    if parts.scheme!='https' or parts.hostname not in HOSTS or parts.username or parts.password:
        raise ValueError('URL is outside approved source hosts')
    path=OUT/f'V85_{key.upper()}_RECEIPT.json'
    if path.exists():
        note=json.loads(path.read_bytes())
        if note['scope_sha256']!=budget.pin or note['url']!=url or note['method']!=method:
            raise ValueError('Previously pinned receipt differs')
        return note,checked_asset(private(),note).read_bytes() if 'file' in note else b''
    rows=budget.records()
    if any(not r['end'] or r['purpose']==key for r in rows):
        raise ValueError('Unresolved or repeat request reservation')
    room=scope['max_received_bytes']-sum(r['bytes'] or 0 for r in rows)
    age=(datetime.now(UTC)-datetime.fromisoformat(rows[0]['start'])).total_seconds() if rows else 0
    if room<2 or len(rows)>=budget.total or age+52>=scope['max_wall_seconds']:
        raise ValueError('Stage budget spent')
    provider_headers=dict(headers or {})
    if parts.hostname=='api.epa.gov':
        provider_headers['x-api-key']=os.environ.get('EPA_CAM_API_KEY') or os.environ.get('EPA_API_KEY') or 'DEMO_KEY'
    try:
        meta,data=send(session,budget,'public',method,url,key,min(cap,room-1),provider_headers)
    except (ValueError,requests.RequestException) as exc:
        latest=budget.records()[-1]
        meta=dict(code=latest['status'],bytes=latest['bytes'],error=type(exc).__name__)
        data=b''
    if data:
        meta=retain(data,private()/f'{key}.payload',meta)
    note=dict(**meta,url=url,scope_sha256=budget.pin,method=method)
    atomically(path,note)
    return note,data


def http():
    session=requests.Session()
    session.auth=lambda req: req
    return session


def aqs(base,service,site,parameter,start,end):
    if len(site)!=9 or not site.isdigit() or any(d.year!=start.year for d in (start,end)) or end<start:
        raise ValueError('AQS range or site malformed')
    params=dict(email='test@aqs.api',key='test',param=parameter,bdate=start.strftime('%Y%m%d'),
                edate=end.strftime('%Y%m%d'),state=site[0:2],county=site[2:5],site=site[5:])
    return f'{base}/{service}/bySite?'+urlencode(params)


def receptor():
    config,budget=state('receptor')
    results={}
    with http() as session:
        try:
            for key in ('epa_schema','epa_facility_martin','epa_martin_emissions'):
                meta,_=call(session,config,budget,key,config['links'][key],cap=850000)
                results[key]=(meta['code'],meta['bytes'])
            for name,row in config['stations'].items():
                for lo,hi in config['predeclared_dates']:
                    if row['role']=='conditional_reference' and lo.startswith('2024-02'):
                        continue
                    start,end=map(datetime.fromisoformat,(lo,hi))
                    path=aqs(config['links']['aqs'],'sampleData',row['id'],'42401,42602,42101',start,end)
                    name2=f'aqs_{name}_{start:%m}'
                    meta,_=call(session,config,budget,name2,path,cap=700000)
                    results[name2]=(meta['code'],meta['bytes'])
        finally:
            atomically(OUT/'V85_RECEPTOR_LEDGER.json',budget.records())
    return results


def catalog_url(scope,gas,day):
    d=datetime.fromisoformat(day)
    w,s,e,n=scope['work_domain']
    poly=f'POLYGON (({w} {s},{e} {s},{e} {n},{w} {n},{w} {s}))'
    filt=(f"Collection/Name eq 'SENTINEL-5P' and startswith(Name,'S5P_OFFL_{scope['products'][gas]}') "
          f"and ContentDate/Start ge {day}T00:00:00Z and ContentDate/Start lt {(d+timedelta(days=1)).date()}T00:00:00Z "
          f"and OData.CSC.Intersects(area=geography'SRID=4326;{poly}')")
    params={'$filter':filt,'$top':12,'$select':'Id,Name,ContentDate,ContentLength,PublicationDate,GeoFootprint,S3Path,Online'}
    return scope['sites']['catalogue']+'?'+urlencode(params)


def catalogs():
    scope,budget=state('satellite')
    result={}
    with http() as session:
        try:
            for day in scope['dates']:
                for gas in scope['products']:
                    if day[:4]!='2023':
                        raise ValueError('Pre-2024 development-only scene guard')
                    k=f'catalog_{gas}_{day[-2:]}'
                    receipt,body=call(session,scope,budget,k,catalog_url(scope,gas,day),cap=450000)
                    if receipt['code']==200:
                        packet=json.loads(body)
                        if '@odata.nextLink' in packet:
                            raise ValueError('Unexpected catalogue pagination')
                        for p in packet['value']:
                            if not p['Name'].startswith('S5P_OFFL_'+scope['products'][gas]) or p['ContentDate']['Start'][:10]!=day:
                                raise ValueError('Unregistered satellite scene')
                        result[k]=packet['value']
                    else:
                        result[k]=[]
        finally:
            atomically(OUT/'V85_SATELLITE_LEDGER.json',budget.records())
    atomically(OUT/'V85_CATALOG_SCENES.json',result)
    return {k:len(v) for k,v in result.items()}


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('stage',choices=('receptor','catalog'))
    print(json.dumps(receptor() if cli.parse_args().stage=='receptor' else catalogs()))
