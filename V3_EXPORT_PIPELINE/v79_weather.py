"""Qualify bounded forecast-weather snapshots and precipitation diagnostic strata."""

import argparse
from datetime import datetime
from hashlib import sha256
from itertools import groupby
import json
from math import isfinite

import requests

from .v76_ads import atomically, sealed_scope, utcnow
from .v79_acquire import OUT, PREFLIGHT, private

VARIABLES={'boundary_layer_height':'m','relative_humidity_2m':'%','precipitation':'mm',
           'temperature_2m':'°C','temperature_925hPa':'°C','surface_pressure':'hPa',
           'wind_speed_10m':'m/s','wind_direction_10m':'°'}


def download(endpoint,params,filename,cap):
    file=private()/filename
    proof=OUT/(filename+'.receipt.json')
    if proof.exists():
        receipt=json.loads(proof.read_bytes())
        if receipt.get('sha256') and sha256(file.read_bytes()).hexdigest()!=receipt['sha256']:
            raise ValueError('Cached weather content SHA differs')
        return receipt,json.loads(file.read_bytes()) if file.exists() else None
    requested=utcnow()
    try:
        with requests.get(endpoint,params=params,timeout=(8,28),stream=True,allow_redirects=False) as response:
            status=response.status_code
            body=response.raw.read(cap+1,decode_content=True)
            vendor_date=response.headers.get('Date')
    except requests.RequestException as exc:
        receipt=dict(state='UNAVAILABLE',error_type=type(exc).__name__,body_bytes=0,authority=endpoint)
        atomically(proof,receipt)
        return receipt,None
    record=dict(state='RECEIVED' if status==200 and len(body)<=cap else 'REJECTED',
                http_status=status,file=filename,body_bytes=len(body),endpoint=endpoint,parameters=params,
                requested_utc=requested,received_utc=utcnow(),http_response_date=vendor_date)
    if record['state']!='RECEIVED':
        atomically(proof,record)
        return record,None
    data=json.loads(body)
    record['sha256']=sha256(body).hexdigest()
    part=file.with_suffix('.part')
    part.write_bytes(body)
    part.replace(file)
    atomically(proof,record)
    return record,data


def extract(response,day,variables,hours):
    timestamp=response['hourly']['time']
    wanted=[f'{day}T{hour:02}:00' for hour in hours]
    if response['utc_offset_seconds']!=0 or len(set(timestamp))!=len(timestamp):
        raise ValueError('Invalid time metadata in meteorology response')
    if any(response['hourly_units'][v]!=units for v,units in variables.items()):
        raise ValueError('Weather physical units differ')
    by_time={t:i for i,t in enumerate(timestamp)}
    output={v:[response['hourly'][v][by_time[t]] for t in wanted] for v in variables}
    if any(any(x is None or not isfinite(x) for x in seq) for seq in output.values()):
        raise ValueError('Weather variable incomplete at requested hours')
    return output


def forecast_probe():
    scope,pin=sealed_scope(PREFLIGHT)
    plan=scope['weather_probe']
    details=[]
    for day in plan['init_dates']:
        coords=plan['locations']
        request=dict(latitude=','.join(str(c[0]) for c in coords),longitude=','.join(str(c[1]) for c in coords),
                     run=day+'T00:00',models='ecmwf_ifs025',start_date=day,end_date=day,timezone='GMT',
                     hourly=','.join(VARIABLES),wind_speed_unit='ms',cell_selection='nearest')
        note,asset=download('https://single-runs-api.open-meteo.com/v1/forecast',request,f'IFS_{day}.json',plan['max_bytes_each'])
        proof=dict(day=day,receipt=note,availability_as_of_2025_proven=False)
        if isinstance(asset,list):
            sites=[]
            try:
                if len(asset)!=len(coords):
                    raise ValueError('Forecast point roster differs')
                for cell,point in zip(asset,coords,strict=True):
                    feature=extract(cell,day,VARIABLES,range(9,16))
                    sites.append(dict(coordinate=point,grid_point=[cell['latitude'],cell['longitude']],
                                      lead_hours=[9,10,11,12,13,14,15],variables=feature))
                proof.update(status='ARCHIVED_SINGLE_RUN_QUALIFIED',sites=sites,
                             provider_initialization_is_request_parameter=True)
            except (KeyError,ValueError) as exc:
                proof.update(status='UNQUALIFIED_WEATHER_PAYLOAD',error_type=type(exc).__name__)
        details.append(proof)
    atomically(OUT/'V79_ISSUED_WEATHER_PROBE.json',dict(scope_sha256=pin,actual_release_receipts=False,results=details))
    return details


def wet_diagnostic(plan):
    # Reanalysis is used exclusively to label weather at verification, never as a feature.
    results={}
    sites=list(plan['coords_deg'])
    request=dict(latitude=','.join(str(plan['coords_deg'][s][0]) for s in sites),
                 longitude=','.join(str(plan['coords_deg'][s][1]) for s in sites),
                 hourly='precipitation',models='era5',timezone='GMT',cell_selection='nearest')
    for fold in ('spring','autumn'):
        a,b=plan['dates'][fold]
        query=dict(request,start_date=a,end_date=b)
        note,payload=download('https://archive-api.open-meteo.com/v1/archive',query,f'ERA5_RAIN_{fold}.json',900000)
        if not isinstance(payload,list) or len(payload)!=len(sites):
            continue
        for site,cell in zip(sites,payload,strict=True):
            hourly=cell['hourly']
            if cell['utc_offset_seconds'] or cell['hourly_units']['precipitation']!='mm':
                raise ValueError('Unexpected ERA5 rainfall clock or unit')
            series=zip(hourly['time'],hourly['precipitation'],strict=True)
            for day,group in groupby(series,lambda row:row[0][:10]):
                values=[x for t,x in group if 10<=int(t[11:13])<=15]
                if len(values)==6 and all(x is not None and isfinite(x) and x>=0 for x in values):
                    results[site,day]=sum(values)
    return results


def verify_cached_runs():
    """Check the usable subset in the two bounded retry responses offline."""
    scope,_=sealed_scope(PREFLIGHT)
    plan=scope['weather_probe']
    fields={k:v for k,v in VARIABLES.items() if k!='temperature_925hPa'}
    outcomes=[]
    for day in plan['init_dates']:
        name=f'IFS_retry_{day}.json'
        receipt=json.loads((OUT/(name+'.receipt.json')).read_bytes())
        content=(private()/name).read_bytes()
        if receipt['sha256']!=sha256(content).hexdigest():
            raise ValueError('Weather retry content differs')
        sites=[]
        for point,cell in zip(plan['locations'],json.loads(content),strict=True):
            features=extract(cell,day,fields,range(9,16))
            sites.append(dict(point=point,grid_point=[cell['latitude'],cell['longitude']],
                              finite_forecast_hours=7,values=features,
                              finite_925hPa_hours=sum(x is not None for x in cell['hourly']['temperature_925hPa']),
                              temperature_925hPa_unit=cell['hourly_units']['temperature_925hPa']))
        outcomes.append(dict(init_in_archive_query=day+'T00:00Z',byte_count=len(content),
                             sha256=receipt['sha256'],locations=sites))
    proof=dict(verified_surface_subset=fields,original_publication_time_verified=False,
               pressure_level_temperature_usable=False,forecast_scope='two cycles at two French points',
               lead_hours=list(range(9,16)),records=outcomes)
    atomically(OUT/'V79_ISSUED_WEATHER_QUALIFICATION.json',proof)
    return proof


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify-cached',action='store_true')
    if parser.parse_args().verify_cached:
        print(json.dumps({'qualified_cycles':len(verify_cached_runs()['records'])}))
    else:
        print(json.dumps([dict(day=r['day'],http=r['receipt'].get('http_status'),bytes=r['receipt']['body_bytes'],
                               status=r.get('status',r['receipt']['state'])) for r in forecast_probe()]))
