"""Bounded V7.9 French D0 acquisition and verified private storage."""

import argparse
import json
import os
from pathlib import Path
from time import monotonic, sleep
import re

import requests

from .contract import ROOT, digest
from .v76_ads import ads_session, asset_href, atomically, json_call, licence_check, sealed_scope, utcnow
from .v77_france_acquire import completed_zip

OUT=ROOT/'experiments/AIRQ_ASTRA_V7_9_REGIME_FUSION_20261204'
PREFLIGHT=OUT/'V79_ACQUISITION_SCOPE.json'


def private():
    path=Path(os.environ['LOCALAPPDATA'])/'AirQAstra/V7-9-Private'
    if not path.is_dir() or path.resolve()!=path or 'onedrive' in str(path).casefold():
        raise ValueError('Protected V7.9 directory unavailable')
    return path


def request(window):
    return dict(variable=['particulate_matter_2.5um'],country=['france'],type=['raw','mos_optimised'],
                leadtime_hour=['0-23'],year=[window['year']],month=window['month'],
                day=[str(day).zfill(2) for day in range(1,window['days']+1) if str(day).zfill(2) not in window.get('omit',())],include_station_metadata='yes')


def receive(session,auth,scope,pin,window,until):
    stem=window['name']
    data=private()
    receipt=OUT/f'V79_ADS_{stem}.json'
    asset=data/f'{stem}.zip'
    if receipt.exists():
        proof=json.loads(receipt.read_bytes())
        if proof['scope_sha256']!=pin or ('sha256' in proof and digest(asset)!=proof['sha256']):
            raise ValueError('Recovered result differs from the receipt')
        return proof
    handle=data/f'{stem}_job.json'
    if handle.exists():
        job=json.loads(handle.read_bytes())
    else:
        claim=data/f'{stem}.claim'
        with claim.open('x',encoding='ascii') as reserved:
            reserved.write(pin)
        start=utcnow()
        code,body=json_call(session,f'/retrieve/v1/processes/{scope["forecast_product"]}/execution',
                            auth,{'inputs':request(window)})
        key=body.get('jobID') or body.get('job_id')
        if code!=201 or not isinstance(key,str) or not re.fullmatch(r'[A-Za-z0-9-]{12,80}',key):
            raise ValueError('ADS submission outcome requires inspection before retry')
        job=dict(job=key,scope_sha256=pin,submitted_utc=start)
        atomically(handle,job)
    if job['scope_sha256']!=pin:
        raise ValueError('ADS handle belongs to another scope')
    uri='/retrieve/v1/jobs/'+job['job']
    while True:
        code,body=json_call(session,uri,auth)
        state=body.get('status')
        proof=dict(scope_sha256=pin,window=stem,submitted_utc=job['submitted_utc'],checked_utc=utcnow(),http=code)
        if code==200 and state in ('successful','succeeded','completed'):
            result_status,result=json_call(session,uri+'/results',auth)
            if result_status!=200:
                raise ValueError('ADS result is not accessible')
            proof.update(completed_zip(session,asset_href(result),asset,scope['per_archive_limit_bytes']),
                         state='DOWNLOADED',file=asset.name)
            atomically(receipt,proof)
            return proof
        if code==200 and state in ('failed','rejected','dismissed','cancelled','canceled'):
            diagnostic,response=json_call(session,uri+'/receipt',auth)
            msg=str(response.get('traceback','')).lower()
            proof.update(state=state.upper(),diagnostic_http=diagnostic,
                         reason=('NO_DATA' if 'no data' in msg or 'not found' in msg else
                                 'DATASET_QUEUE_LIMIT' if 'maximum number queued requests' in msg else 'PROVIDER_FAILURE'))
            atomically(receipt,proof)
            return proof
        if code!=200 or monotonic()>=until:
            proof.update(state='PENDING',provider_status=state if state in ('accepted','running','queued') else None)
            atomically(OUT/f'V79_ADS_{stem}_LAST_POLL.json',proof)
            return proof
        sleep(8)


def run(wait):
    scope,pin=sealed_scope(PREFLIGHT)
    session,auth=ads_session()
    with session:
        licence_check(session,auth)
        until=monotonic()+wait
        for window in scope['windows']:
            result=receive(session,auth,scope,pin,window,until)
            print(json.dumps(result),flush=True)
            if result['state']=='PENDING':
                break


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--wait-seconds',type=int,default=120)
    opts=cli.parse_args()
    try:
        run(opts.wait_seconds)
    except (requests.RequestException,OSError,ValueError,KeyError) as exc:
        print(json.dumps({'status':'ACQUISITION_INTERRUPTED','exception_type':type(exc).__name__}))
        raise SystemExit(2)
