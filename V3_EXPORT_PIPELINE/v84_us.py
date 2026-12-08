"""Bounded public US emissions and monitor source acquisition."""

import argparse
from datetime import UTC, datetime
import json
import os
from urllib.parse import urlsplit

import requests

from .v76_ads import atomically, sealed_scope
from .v76_qualification import checked_asset
from .v80_acquire import Budget, retain, send
from .v84_acquire import OUT, private

SCOPE=OUT/'V84_US_SCOPE.json'
HOSTS={'api.epa.gov','aqs.epa.gov','noaa-gfs-bdp-pds.s3.amazonaws.com','noaa-hrrr-bdp-pds.s3.amazonaws.com','gaftp.epa.gov',
       'gml.noaa.gov','www.deq.nd.gov','api.eia.gov'}


def select_header(host):
    if host!='api.epa.gov':
        return None
    key=os.environ.get('EPA_CAM_API_KEY') or os.environ.get('EPA_API_KEY') or 'DEMO_KEY'
    return {'x-api-key':key,'Accept':'application/json'}


def transfer(session,budget,scope,key,asset,request_headers=None):
    url,cap=asset
    host=urlsplit(url).hostname
    if host not in HOSTS:
        raise ValueError('Unexpected US provider')
    note=OUT/f'V84_US_{key.upper()}_RECEIPT.json'
    if note.exists():
        old=json.loads(note.read_bytes())
        if old['url']!=url or old['scope_sha256']!=budget.pin:
            raise ValueError('US receipt outside scope')
        if 'file' in old:
            checked_asset(private(),old)
        return old
    rows=budget.records()
    if any(r['purpose']==key or r['end'] is None for r in rows):
        raise ValueError('An unresolved or duplicate request is on the ledger')
    left=scope['max_received_bytes']-sum(r['bytes'] or 0 for r in rows)
    if left<=1 or (rows and (datetime.now(UTC)-datetime.fromisoformat(rows[0]['start'])).total_seconds()+52>
                   scope['max_wall_seconds']):
        raise ValueError('US stage allowance exhausted')
    try:
        headers={**(select_header(host) or {}),**(request_headers or {})}
        meta,body=send(session,budget,'public','GET' if cap else 'HEAD',url,key,min(cap,left-1),headers)
    except (ValueError,requests.RequestException) as exc:
        last=budget.records()[-1]
        meta=dict(code=last['status'],bytes=last['bytes'],error=type(exc).__name__)
        body=b''
    if body:
        meta=retain(body,private()/f'us_{key}.payload',meta)
    proof=dict(**meta,url=url,scope_sha256=budget.pin)
    atomically(note,proof)
    return proof


def run(supplement=None):
    single_site=supplement=='ONSET_STATION_SCOPE'
    scope,pin=sealed_scope(OUT/'V84_ONSET_STATION_SCOPE.json' if single_site else SCOPE)
    assets=scope['assets']
    if supplement and not single_site:
        amendment,_=sealed_scope(OUT/f'V84_US_{supplement}.json')
        assets=amendment['assets']
    budget=Budget(private()/('onsets_attempts.sqlite3' if single_site else 'us_attempts.sqlite3'),scope,pin)
    status={}
    try:
        with requests.Session() as session:
            session.auth=lambda request: request
            for key,item in assets.items():
                proof=transfer(session,budget,scope,key,item)
                status[key]={k:proof.get(k) for k in ('code','bytes','length','error')}
    finally:
        atomically(OUT/f'V84_US_{supplement or "PRIMARY"}_LEDGER.json',budget.records())
    return status


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--supplement',choices=('RECOVERY','ONSET_STATION_SCOPE'))
    print(json.dumps(run(cli.parse_args().supplement)))
