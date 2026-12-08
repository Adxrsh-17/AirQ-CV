"""Bounded, resumable acquisitions for the V8.0 source feasibility pilot."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
from time import monotonic, sleep
from urllib.parse import urlsplit

import requests

from .contract import ROOT, digest
from .v3d_gfs_source import NODD, object_prefix
from .v76_ads import API, ads_session, asset_href, atomically, sealed_scope, utcnow

OUT=ROOT/'experiments/AIRQ_ASTRA_V8_0_PHYSICS_MULTIPOLLUTANT_20261204'
PROTOCOL=OUT/'V80_ACQUISITION_PROTOCOL.json'
EEA='https://eeadmz1batchservice02.blob.core.windows.net/airquality-p-e1a/FR/'
CODES={'NO2':8,'CO':10,'SO2':1,'O3':7,'PM10':5,'PM25':6001}


def private():
    path=Path(os.environ['LOCALAPPDATA'])/'AirQAstra/V8-0-Private'
    if not path.is_dir() or path.resolve()!=path or 'onedrive' in str(path).casefold():
        raise ValueError('Protected offline payload store is unavailable')
    return path


class Budget:
    def __init__(self, path,scope,pin):
        self.path=path
        self.pin=pin
        self.limits=scope['request_limit_by_track']
        self.total=scope['total_attempt_limit']
        if sum(self.limits.values())!=self.total:
            raise ValueError('Registered total differs from component budgets')
        with sqlite3.connect(self.path,timeout=20) as db:
            db.execute('CREATE TABLE IF NOT EXISTS attempt (id INTEGER PRIMARY KEY, pin TEXT NOT NULL,'
                       'track TEXT NOT NULL, method TEXT NOT NULL, host TEXT NOT NULL, purpose TEXT NOT NULL,'
                       'start TEXT NOT NULL, end TEXT, status INTEGER, bytes INTEGER, error TEXT)')

    def reserve(self,track,method,host,purpose):
        with sqlite3.connect(self.path,timeout=20) as db:
            db.execute('BEGIN IMMEDIATE')
            rows=dict(db.execute('SELECT track,COUNT(*) FROM attempt GROUP BY track'))
            foreign=db.execute('SELECT 1 FROM attempt WHERE pin!=? LIMIT 1',(self.pin,)).fetchone()
            if foreign or rows.get(track,0)>=self.limits[track] or sum(rows.values())>=self.total:
                raise ValueError('Attempt budget unavailable or exhausted')
            if method=='POST' and db.execute('SELECT 1 FROM attempt WHERE track=? AND method=? AND purpose=?',
                                             (track,method,purpose)).fetchone():
                raise ValueError('Duplicate submission prevented')
            return db.execute('INSERT INTO attempt(pin,track,method,host,purpose,start) VALUES(?,?,?,?,?,?)',
                              (self.pin,track,method,host,purpose,utcnow())).lastrowid

    def finish(self, number, status, cost, error):
        with sqlite3.connect(self.path,timeout=20) as db:
            db.execute('UPDATE attempt SET end=?,status=?,bytes=?,error=? WHERE id=? AND end IS NULL',
                       (utcnow(),status,cost,error,number))

    def records(self):
        with sqlite3.connect(self.path,timeout=20) as db:
            db.row_factory=sqlite3.Row
            return [dict(r) for r in db.execute('SELECT * FROM attempt ORDER BY id')]


def send(session,budget,track,method,url,purpose,cap,headers=None,query=None):
    uri=urlsplit(url)
    if uri.scheme!='https' or not uri.hostname or uri.username or uri.password or 'openaq' in uri.hostname:
        raise ValueError('Unregistered HTTP authority')
    number=budget.reserve(track,method,uri.hostname,purpose)
    received=bytearray()
    status=None
    try:
        with session.request(method,url,headers=headers,json=query,timeout=(12,40),stream=True,
                             allow_redirects=False) as response:
            status=response.status_code
            while len(received)<=cap:
                piece=response.raw.read(min(cap+1-len(received),65536),decode_content=True)
                if not piece:
                    break
                received.extend(piece)
            if len(received)>cap:
                raise ValueError('HTTP body exceeded registered cap')
            proof=dict(attempt=number,code=status,bytes=len(received),received_utc=utcnow(),
                       etag=response.headers.get('ETag'),modified=response.headers.get('Last-Modified'),
                       length=response.headers.get('Content-Length'),range=response.headers.get('Content-Range'))
    except Exception as exc:
        budget.finish(number,status,len(received),type(exc).__name__)
        raise
    budget.finish(number,status,len(received),None)
    return proof,bytes(received)


def retain(body, target, proof):
    part=target.with_suffix(target.suffix+'.part')
    part.write_bytes(body)
    part.replace(target)
    return dict(**proof,file=target.name,sha256=sha256(body).hexdigest())


def ads_meta(session,token,budget,channel,method,endpoint,purpose,scope,query=None):
    receipt,body=send(session,budget,channel,method,API+endpoint,purpose,scope['max_single_metadata_response_bytes'],
                      {**token,'Accept':'application/json'},query)
    try:
        packet=json.loads(body)
    except ValueError:
        packet={}
    return receipt,packet


def ads_access(scope,pin,budget):
    receipt_path=OUT/'V80_ADS_ACCESS.json'
    if receipt_path.exists():
        result=json.loads(receipt_path.read_bytes())
        if result['scope_sha256']!=pin:
            raise ValueError('ADS access receipt is out of scope')
        return result
    session,auth=ads_session()
    with session:
        proof,packet=ads_meta(session,auth,budget,'licence','GET','/profiles/v1/account/licences','license metadata',scope)
    accepted=[r['revision'] for r in packet.get('licences',[]) if r.get('id')=='cc-by']
    result=dict(code=proof['code'],cc_by=accepted,scope_sha256=pin,access_ok=proof['code']==200 and bool(accepted))
    atomically(receipt_path,result)
    return result


def ads_job(name,scope,pin,budget,wait):
    cfg=scope[name]
    final=OUT/f'V80_ADS_{name.upper()}.json'
    cached=private()/cfg['file']
    if final.exists():
        proof=json.loads(final.read_bytes())
        if proof['scope_sha256']!=pin or ('sha256' in proof and digest(cached)!=proof['sha256']):
            raise ValueError('The prior result differs from its receipt')
        return proof
    if not ads_access(scope,pin,budget)['access_ok']:
        raise ValueError('The configured ADS account has not verified access')
    handle=private()/f'{name}.job.json'
    session,auth=ads_session()
    with session:
        if handle.exists():
            job=json.loads(handle.read_bytes())
        else:
            proof,result=ads_meta(session,auth,budget,name,'POST',f'/retrieve/v1/processes/{cfg["dataset"]}/execution',
                                  'submit pinned dataset request',scope,{'inputs':cfg['request']})
            key=result.get('jobID') or result.get('job_id') or result.get('id')
            if proof['code']!=201 or not isinstance(key,str) or not re.fullmatch(r'[0-9a-zA-Z-]{12,80}',key):
                reason=result.get('detail','')
                safe_summary='provider rejected requested selection' if reason else 'no usable job identifier'
                record=dict(state='SUBMISSION_UNVERIFIED',scope_sha256=pin,code=proof['code'],reason=safe_summary)
                atomically(final,record)
                return record
            job=dict(key=key,submitted=proof['received_utc'],scope_sha256=pin)
            atomically(handle,job)
        if job['scope_sha256']!=pin:
            raise ValueError('Saved job is outside the sealed request scope')
        endpoint='/retrieve/v1/jobs/'+job['key']
        end=monotonic()+wait
        while True:
            reply,state=ads_meta(session,auth,budget,name,'GET',endpoint,'poll saved job',scope)
            status=state.get('status')
            record=dict(scope_sha256=pin,state='PENDING',submitted_utc=job['submitted'],status_code=reply['code'],
                        receipt_utc=reply['received_utc'],provider_state=status)
            if reply['code']==200 and status in ('successful','completed','succeeded'):
                r,packet=ads_meta(session,auth,budget,name,'GET',endpoint+'/results','read saved job result',scope)
                if r['code']!=200:
                    raise ValueError('ADS result metadata is unavailable')
                asset,body=send(session,budget,name,'GET',asset_href(packet),'download pinned archive',cfg['cap_bytes'])
                if asset['code']!=200 or len(body)==0:
                    raise ValueError('ADS archive transfer failed')
                record.update(retain(body,cached,asset),state='DOWNLOADED')
                atomically(final,record)
                return record
            if status in ('failed','rejected','canceled','cancelled','dismissed'):
                detail,packet=ads_meta(session,auth,budget,name,'GET',endpoint+'/receipt','read provider failure status',scope)
                content=json.dumps(packet).lower()
                record.update(state='JOB_FAILED',reason='NO_DATA' if 'no data' in content else 'PROVIDER_REJECTION',
                              failure_receipt_code=detail['code'])
                atomically(final,record)
                return record
            atomically(OUT/f'V80_ADS_{name.upper()}_CHECKPOINT.json',record)
            if monotonic()>=end or reply['code']!=200:
                return record
            sleep(min(20,max(0,end-monotonic())))


def eea(scope,budget):
    plan=scope['observations']
    proofs=[]
    with requests.Session() as session:
        for site,item in plan['sites'].items():
            for species in item['species']:
                if species=='PM25' and site in plan['reuse_existing_pm25_sites']:
                    try:
                        cached_pm25(site)
                    except FileNotFoundError:
                        pass  # Registered site and field with no eligible predecessor payload.
                    else:
                        continue
                name=f'SPO-{site}_{CODES[species]}.parquet'
                proof_path=OUT/f'V80_EEA_{site}_{species}.json'
                if proof_path.exists():
                    proof=json.loads(proof_path.read_bytes())
                else:
                    note,body=send(session,budget,'eea','GET',EEA+name,f'{site} {species}',plan['per_file_bytes'])
                    proof=dict(note,station=site,species=species,scope_sha256=budget.pin)
                    if note['code']==200 and body.startswith(b'PAR1') and body.endswith(b'PAR1') and note['etag']:
                        proof.update(retain(body,private()/name,note),state='DOWNLOADED')
                    else:
                        proof['state']='UNAVAILABLE_OR_UNQUALIFIED'
                    atomically(proof_path,proof)
                proofs.append(proof)
    return proofs


def cached_pm25(site):
    from .v79_acquire import OUT as V79, private as v79_private
    from .v79_preflight import existing_eea
    from .v76_qualification import checked_asset

    proof=V79/f'V79_EEA_{site}.json'
    return checked_asset(v79_private(),json.loads(proof.read_bytes())) if proof.exists() else existing_eea(site)


def field_bounds(index, labels,lead,object_size):
    rows=[line.split(':') for line in index.decode('ascii').splitlines()]
    offsets=[int(r[1]) for r in rows]+[object_size]
    if offsets[0]!=0 or any(a>=b for a,b in zip(offsets,offsets[1:])):
        raise ValueError('Invalid GRIB message offsets')
    for name,level in labels:
        found=[i for i,r in enumerate(rows) if tuple(r[3:6])==(name,level,f'{lead} hour fcst')]
        if len(found)!=1:
            raise ValueError('Missing or duplicate GFS pressure field')
        i=found[0]
        yield name,level,offsets[i],offsets[i+1]-1


def weather(scope,budget):
    weather=scope['weather']
    reports=[]
    with requests.Session() as session:
        for cycle in weather['cycles']:
            dt=datetime.fromisoformat(cycle)
            key=dt.strftime('%Y%m%d%H')
            out=OUT/f'V80_GFS_{key}.json'
            if out.exists():
                reports.append(json.loads(out.read_bytes()))
                continue
            url=NODD+object_prefix(dt)+f'{weather["lead"]:03d}'
            report=dict(scope_sha256=budget.pin,cycle=cycle,lead=weather['lead'],fields=[])
            proof,_=send(session,budget,'weather','HEAD',url,f'{key} object metadata',10000)
            report['object']=proof
            if proof['code']==200 and proof['etag'] and proof['length']:
                idx,body=send(session,budget,'weather','GET',url+'.idx',f'{key} GRIB index',weather['cap_index_bytes'])
                report['index']=idx
                report['index_sha256']=sha256(body).hexdigest()
                if idx['code']==200:
                    for name,level,start,end in field_bounds(body,weather['fields'],weather['lead'],int(proof['length'])):
                        if end-start+1>weather['cap_per_field_bytes']:
                            raise ValueError('Pressure message exceeds scope')
                        h={'Range':f'bytes={start}-{end}','If-Match':proof['etag']}
                        field=f'{name}_{level.split()[0]}'
                        note,body=send(session,budget,'weather','GET',url,f'{key} {field}',end-start+1,h)
                        if (note['code']==206 and note['etag']==proof['etag'] and len(body)==end-start+1
                                and note['range']==f'bytes {start}-{end}/{proof["length"]}'
                                and body.startswith(b'GRIB') and body.endswith(b'7777')):
                            item=retain(body,private()/f'gfs_{key}_{field}.grib',note)
                            report['fields'].append(dict(item,parameter=name,level=level))
            atomically(out,report)
            reports.append(report)
    return reports


def state():
    plan,pin=sealed_scope(PROTOCOL)
    return plan,pin,Budget(private()/'attempts.sqlite3',plan,pin)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('channel',choices=('licence','point','regional','column','eea','weather','ledger'))
    parser.add_argument('--wait-seconds',type=int,default=0)
    args=parser.parse_args()
    plan,pin,budget=state()
    try:
        if args.channel=='licence':
            result=ads_access(plan,pin,budget)
        elif args.channel=='eea':
            result=eea(plan,budget)
        elif args.channel=='weather':
            result=weather(plan,budget)
        elif args.channel=='ledger':
            result=budget.records()
            atomically(OUT/'V80_REQUEST_LEDGER.json',result)
        else:
            result=ads_job(args.channel,plan,pin,budget,args.wait_seconds)
        print(json.dumps(result if isinstance(result,dict) else dict(records=len(result))))
    except (OSError,KeyError,ValueError,requests.RequestException) as exc:
        print(json.dumps({'status':'FAILED_CLOSED','exception':type(exc).__name__}))
        raise SystemExit(2)


if __name__=='__main__':
    main()
