"""Retrieve sealed small-area CAMS fields one job at a time."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
import re
from time import monotonic, sleep
from urllib.parse import urlsplit

from .contract import ROOT
from .v76_ads import API, ads_session, asset_href, atomically, sealed_scope
from .v76_qualification import checked_asset
from .v80_acquire import Budget, retain, send

OUT=ROOT/'experiments/AIRQ_ASTRA_V8_4_PHYSICAL_SOURCES_20261206'
SCOPE=OUT/'V84_CHENNAI_SCOPE.json'
READY={'successful','completed','succeeded'}
TERMINAL={'failed','dismissed','rejected','cancelled','canceled'}


def private():
    cache=Path(os.environ['LOCALAPPDATA'])/'AirQAstra/V8-4-Private'
    if not cache.is_dir() or cache.resolve()!=cache or cache.is_relative_to(ROOT) or 'onedrive' in str(cache).casefold():
        raise ValueError('Approved unsynced store required')
    return cache


def request(scope,kind):
    cycle=datetime.fromisoformat(scope['cycle'])
    day=cycle.date().isoformat()
    options=dict(date=[day+'/'+day],time=[cycle.strftime('%H:%M')],type=['forecast'],
                 leadtime_hour=list(map(str,scope['bracket_steps'])),area=scope['area'],data_format='grib',
                 variable=scope[kind+'_variables'])
    if kind=='profile':
        options['model_level']=list(map(str,range(1,scope['profile_levels']+1)))
    return {'inputs':options}


def left(scope,budget,kind):
    rows=budget.records()
    if any(not r['end'] for r in rows):
        raise ValueError('Unresolved HTTP attempt requires manual ledger recovery')
    used=sum(r['track']==kind for r in rows)
    return scope['request_limit_by_track'][kind]-used,scope['max_received_bytes']-sum(r['bytes'] or 0 for r in rows)


def call(session,scope,budget,kind,purpose,url,cap,deadline,auth=None,inputs=None):
    slots,room=left(scope,budget,kind)
    if slots<=0 or room<=1 or monotonic()+52>deadline:
        raise ValueError('Registered request, byte or wall limit reached')
    host=urlsplit(url).hostname
    allowed={'ads.atmosphere.copernicus.eu','object-store.os-api.cci2.ecmwf.int'}
    if host not in allowed or (auth and host!='ads.atmosphere.copernicus.eu'):
        raise ValueError('Unexpected ADS transfer authority')
    return send(session,budget,kind,'POST' if inputs is not None else 'GET',url,purpose,min(cap,room-1),auth,inputs)


def retrieval(session,auth,scope,budget,kind,deadline):
    receipt=OUT/f'V84_ADS_{kind.upper()}_RECEIPT.json'
    handle=private()/f'cams_{kind}.job.json'
    if receipt.exists():
        saved=json.loads(receipt.read_bytes())
        if saved['scope_sha256']!=budget.pin:
            raise ValueError('Unexpected receipt scope')
        if saved['state']=='DOWNLOADED':
            checked_asset(private(),saved)
            return saved
        if saved['state'] in ('TERMINAL','REJECTED'):
            return saved
    if not handle.exists():
        meta,body=call(session,scope,budget,kind,'submission',API+f'/retrieve/v1/processes/{scope["dataset"]}/execution',
                       350000,deadline,auth,request(scope,kind))
        response=json.loads(body)
        key=response.get('jobID') or response.get('job_id') or response.get('id')
        if meta['code']!=201 or not isinstance(key,str) or not re.fullmatch('[A-Za-z0-9-]{12,80}',key):
            status=dict(state='REJECTED',scope_sha256=budget.pin,http=meta['code'],submission_error_recorded=True)
            retain(body,private()/f'cams_{kind}.submission.json',meta)
            atomically(receipt,status)
            return status
        atomically(handle,dict(key=key,scope_sha256=budget.pin,submitted_utc=meta['received_utc']))
        sleep(42)
    job=json.loads(handle.read_bytes())
    if job['scope_sha256']!=budget.pin:
        raise ValueError('Bad job handle scope')
    route=API+'/retrieve/v1/jobs/'+job['key']
    status=dict(state='PENDING',scope_sha256=budget.pin,submitted_utc=job['submitted_utc'])
    while left(scope,budget,kind)[0]>=3 and monotonic()+53<deadline:
        meta,body=call(session,scope,budget,kind,'check original job',route,350000,deadline,auth)
        state=json.loads(body).get('status')
        status.update(provider_state=state,checked_utc=meta['received_utc'],status_http=meta['code'])
        if state in READY:
            meta,body=call(session,scope,budget,kind,'result manifest',route+'/results',350000,deadline,auth)
            if meta['code']!=200:
                raise ValueError('Missing result manifest')
            asset=asset_href(json.loads(body))
            meta,body=call(session,scope,budget,kind,'download result',asset,scope['download_cap_bytes'],deadline)
            if meta['code']!=200 or not body.startswith((b'GRIB',b'PK')):
                raise ValueError('Unexpected CAMS archive response')
            status.update(retain(body,private()/f'cams_{kind}.payload',meta),state='DOWNLOADED')
            break
        if state in TERMINAL:
            status.update(state='TERMINAL')
            break
        atomically(receipt,status)
        sleep(min(50,max(0,deadline-monotonic()-53)))
    atomically(receipt,status)
    return status


def run():
    scope,pin=sealed_scope(SCOPE)
    budget=Budget(private()/'cams_attempts.sqlite3',scope,pin)
    old=budget.records()
    elapsed=(datetime.now(UTC)-datetime.fromisoformat(old[0]['start'])).total_seconds() if old else 0
    deadline=monotonic()+max(0,scope['max_wall_seconds']-elapsed)
    session,auth=ads_session()
    status={}
    try:
        with session:
            for kind in ('profile','surface'):
                result=retrieval(session,auth,scope,budget,kind,deadline)
                status[kind]=result['state']
                if result['state']!='DOWNLOADED':
                    break
    except (ValueError,OSError,KeyError) as exc:
        status.update(error=type(exc).__name__)
    finally:
        atomically(OUT/'V84_CHENNAI_REQUEST_LEDGER.json',budget.records())
    return status


if __name__=='__main__':
    print(json.dumps(run()))
