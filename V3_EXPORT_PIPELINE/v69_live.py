"""Single authorized OpenAQ fetch and as-of-consistent prospective replay primitives."""

import argparse
from datetime import UTC, datetime, timedelta
import json
import math
import os
from pathlib import Path
import sqlite3

import requests

from .contract import ROOT, digest, utc
from .v68_capture import capture, verify


def eligible_rows(data,first,last):
    if not isinstance(data.get('results'),list): raise ValueError('OpenAQ response lacks measurement records')
    if len(data['results'])>=100: raise ValueError('One-shot response may be paginated')
    clean=[]
    for r in data['results']:
        try:
            start=utc(r['period']['datetimeFrom']['utc']); stop=utc(r['period']['datetimeTo']['utc']); v=r['value']; p=r['parameter']
            flags=r['flagInfo']['hasFlags']; units=p['units'].replace('μ','µ'); pollutant=p['name']
        except (KeyError,TypeError,ValueError,AttributeError):
            continue
        valid_identity=first<=start<stop<=last and stop-start==timedelta(hours=1) and pollutant=='pm25' and units in {'µg/m³','µg/m3','ug/m3'}
        if valid_identity:
            accepted=flags is False and type(v) in (int,float) and math.isfinite(v) and v>=0
            clean.append(dict(start=start.isoformat(),end=stop.isoformat(),available=accepted,pm25=float(v) if accepted else None,unit='ug/m3'))
    return clean


def one_shot(db,binding,first,last,check,send=requests.get):
    now=datetime.now(UTC)
    if not 0<(last-first)/timedelta(hours=1)<=6 or not now-timedelta(days=1)<=first<last<=now:
        raise ValueError('Only a bounded recent predictor window is eligible')
    if (not binding.get('provider_rights_verified') or not binding.get('site_and_sensor_verified') or
        type(binding.get('sensor_id')) is not int or binding['sensor_id']<=0 or binding['site'] not in ('site_293','site_5361','site_5362')):
        raise ValueError('Approved provider binding or identity is missing')
    key=os.environ.get('AIRQ_OPENAQ_KEY')
    if not key: raise ValueError('Set AIRQ_OPENAQ_KEY locally after authorizing the one-shot probe')
    site=binding['site']; sensor=binding['sensor_id']; typed='openaq_'+site
    def fetch():
        url=f'https://api.openaq.org/v3/sensors/{sensor}/measurements'
        params=dict(datetime_from=first.isoformat(),datetime_to=last.isoformat(),limit=100)
        with send(url,params=params,headers={'X-API-Key':key},stream=True,timeout=(8,12),allow_redirects=False) as reply:
            if reply.status_code!=200: return b'',reply.status_code
            b=bytearray()
            for part in reply.iter_content(4096):
                b.extend(part)
                if len(b)>200_000: raise ValueError('Response exceeded probe cap')
            raw=json.loads(b); selected=eligible_rows(raw,first,last)
            body=json.dumps(dict(site=site,sensor=sensor,rows=selected,excluded=len(raw['results'])-len(selected)),allow_nan=False).encode()
            return body,200,dict(station=site,sensor=str(sensor),unit='ug/m3')
    return capture(db,typed,fetch,check)


def as_of(path,cutoff,required):
    verify(path); seen={}; order={}; relevant=[]
    with sqlite3.connect(f'{Path(path).resolve().as_uri()}?mode=ro',uri=True) as db:
        for seal,encoded,body in db.execute('SELECT seal,record,body FROM chain ORDER BY seq'):
            r=json.loads(encoded)
            if r.get('type')!='acquisition' or r['result']!='ok' or utc(r['received'])>cutoff or not r['source'].startswith('openaq_'): continue
            obs=json.loads(body); received=utc(r['received']); event=set()
            for row in obs['rows']:
                end=utc(row['end']); key=(obs['site'],end)
                if end>cutoff: continue
                if key in event: raise ValueError('Ambiguous duplicate interval in a single vintage')
                event.add(key)
                if key not in order or received>=order[key]:
                    seen[key]=dict(value=row['pm25'],available=row['available'],receipt=seal,received=r['received']); order[key]=received
    for site,end in required:
        hit=seen.get((site,end)); relevant.append(dict(site=site,interval_end=end.isoformat(),present=bool(hit and hit['available']),record=hit))
    return relevant


def forecast_delivery_ok(receipt,issue,cycle,receipt_valid_hours,required_hours):
    """Joint availability gate for an authorized original-model adapter."""
    return (receipt.get('type')=='acquisition' and receipt.get('result')=='ok' and cycle<issue and
            cycle<=utc(receipt['received'])<=issue and set(required_hours)<=set(receipt_valid_hours))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',type=Path,required=True); parser.add_argument('--authorization-file',type=Path,required=True)
    parser.add_argument('--authorization-sha256',required=True); args=parser.parse_args()
    if digest(args.authorization_file)!=args.authorization_sha256: raise ValueError('One-shot authorization digest mismatch')
    p=json.loads(args.authorization_file.read_bytes()); now=datetime.now(UTC)
    if p['scope']!='authorized_one_shot_predictors_only' or not now<=utc(p['authorization_expires_utc'])<=now+timedelta(hours=1):
        raise ValueError('Authorization scope or expiration invalid')
    resolved=args.db.resolve()
    if resolved.is_relative_to(ROOT) or 'onedrive' in str(resolved).lower(): raise ValueError('Store prospective payloads outside workspace and sync folders')
    check=dict(measured_at=utc(p['clock_measured_utc']),offset_seconds=p['clock_offset_seconds'])
    receipt=one_shot(resolved,p['binding'],utc(p['first_utc']),utc(p['last_utc']),check)
    print(json.dumps({k:receipt[k] for k in ('result','status','received','seal')}))
