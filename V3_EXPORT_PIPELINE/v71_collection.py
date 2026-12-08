"""Bounded Arumbakkam predictor collection. Runs with the Windows user Python standard library."""

import argparse
from collections import Counter
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from http.client import HTTPException
import json
from math import isfinite
import os
from pathlib import Path
import re
import shutil
import subprocess
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener


PROTOCOL='f66ad8fb3f341ab407f3e1e89fd78f2816f93b01ffe91ce7ff6c0962682fe2f8'
START=datetime(2026,12,7,tzinfo=UTC)
STOP=START+timedelta(days=7)
HOUR=timedelta(hours=1)
QUARTER=HOUR/4
CADENCE=HOUR/2
START_GRACE=timedelta(minutes=4)
SLOTS=336
CAP=80_000_000
META_LIMIT=64_000
DATA_LIMIT=200_000
SENSOR=12236274
META_ROUTE='locations/11581/sensors'
DATA_ROUTE=f'sensors/{SENSOR}/measurements'
LOCAL_ID='AirQAstra/V71-Arumbakkam-20261207'
IST=timedelta(hours=5,minutes=30)


def ts(x):
    t=datetime.fromisoformat(x)
    if t.utcoffset() is None:raise ValueError('Missing timestamp offset')
    return t.astimezone(UTC)


def encode(obj):
    return (json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def hash_bytes(raw):
    return sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, payload, claim=False):
    data=encode(payload)
    tmp=path if claim else path.with_suffix('.part')
    with tmp.open('xb') as stream:
        stream.write(data); stream.flush(); os.fsync(stream.fileno())
    if not claim:tmp.replace(path)
    return hash_bytes(data)


def admitted_config(base,config_sha):
    raw=(base/'execution.json').read_bytes()
    if hash_bytes(raw)!=config_sha:raise ValueError('Execution config hash mismatch')
    config=json.loads(raw)
    expected=dict(protocol_sha256=PROTOCOL,start_utc=START.isoformat(),stop_utc=STOP.isoformat(),
                  location=11581,sensor=SENSOR,maximum_gets=SLOTS+1,storage_cap_bytes=CAP)
    if any(config.get(k)!=v for k,v in expected.items()):raise ValueError('Execution scope differs')
    fixed={'protocol.json':PROTOCOL,'interval_protocol.json':config['interval_protocol_sha256'],
           'poll.py':config['poll_sha256']}
    for p,wanted in fixed.items():
        if hash_bytes((base/p).read_bytes())!=wanted:raise ValueError('Sealed dependency mismatch')
    if ts(read(base/'interval_protocol.json')['evaluation_start_utc'])<=STOP:
        raise ValueError('Independent period conflicts')
    return config


def slot_of(now):
    if not START<=now<STOP:return None
    index=(now-START)//CADENCE
    nominal=START+index*CADENCE
    if now>=nominal+START_GRACE:return None
    return index


def endpoints(start):
    return [start+n*QUARTER for n in range(1,25)]


def metadata_ok(payload):
    hits=[r for r in payload['results'] if r.get('id')==SENSOR]
    return len(hits)==1 and parameter_ok(hits[0]['parameter'])


def parameter_ok(meta):
    return meta['name']=='pm25' and meta['units'].replace('μ','µ') in ('µg/m³','µg/m3','ug/m3')


def quarter_rows(payload, start):
    possible={t:[] for t in endpoints(start)}; outside_or_unmapped=0
    for record in payload['results']:
        try:
            end=ts(record['period']['datetimeTo']['utc'])
        except (KeyError,TypeError,ValueError):
            outside_or_unmapped+=1
            continue
        if end in possible:possible[end].append(record)
        else:outside_or_unmapped+=1
    statuses=[]; values={}
    for end,rows in possible.items():
        name=end.isoformat(); receipt=dict(end_utc=name,start_utc=(end-QUARTER).isoformat(),status='missing',revision_sha256=None)
        if len(rows)>1:receipt['status']='duplicate'
        elif rows:
            raw,=rows
            try:
                period=raw['period']; t0=ts(period['datetimeFrom']['utc']); value=raw['value']; flag=raw['flagInfo']['hasFlags']
                converted=[datetime.fromisoformat(period[field]['local']) for field in ('datetimeFrom','datetimeTo')]
                if t0!=end-QUARTER or period['interval']!='00:15:00' or not parameter_ok(raw['parameter']):
                    raise ValueError('Quarter duration, timestamp or unit mismatch')
                if any(l.utcoffset()!=IST or l.astimezone(UTC)!=u for l,u in zip(converted,(t0,end),strict=True)):
                    raise ValueError('UTC/IST mismatch')
                receipt['status']='eligible' if flag is False and type(value) in (int,float) and isfinite(value) and value>=0 else 'qc_masked'
                if receipt['status']=='eligible':values[name]=float(value)
                revisions={k:hash_bytes(encode(raw[k])) for k in ('revision','revisionId','version','updatedAt','lastModified') if raw.get(k) is not None}
                receipt['upstream_revision_hashes']=revisions
                canonical=dict(sensor=SENSOR,end_utc=name,status=receipt['status'],value=values.get(name),upstream_revisions=revisions)
                receipt['revision_sha256']=hash_bytes(encode(canonical))
            except (KeyError,TypeError,ValueError,AttributeError):
                receipt['status']='schema_or_clock_masked'
                values.pop(name,None)
        statuses.append(receipt)
    return statuses,values,outside_or_unmapped


def complete_hour_values(values, start):
    result={}
    for n in range(1,7):
        end=start+n*HOUR
        quarters=[values.get((end-j*QUARTER).isoformat()) for j in range(4)]
        if all(v is not None for v in quarters):result[end.isoformat()]=sum(quarters)/4
    return result


class RefuseRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch(route, query, secret, cap):
    proof=dict(route=route,http_status=None,bytes=0,response_sha256=None,status='transport_failure',response_headers={})
    request=Request('https://api.openaq.org/v3/'+route+'?'+urlencode(query),
                    headers={'X-API-Key':secret,'Accept-Encoding':'identity'},method='GET')
    when=datetime.now(UTC); data=None
    try:
        try:reply=build_opener(RefuseRedirect()).open(request,timeout=12)
        except HTTPError as response:reply=response
        with reply:
            proof['http_status']=reply.code
            for key in ('ETag','Last-Modified','Date','Retry-After'):
                value=reply.headers.get(key,'')
                proof['response_headers'][key]=value if value and value.isascii() and len(value)<=128 and secret not in value else None
            if reply.headers.get('Content-Encoding','identity').lower()!='identity':
                proof['status']='unexpected_encoding'
            else:
                raw=reply.read(cap); proof.update(bytes=len(raw),response_sha256=hash_bytes(raw),status='http_failure')
                if len(raw)>=cap:proof['status']='body_cap_partial_hash'
                elif reply.code==200:
                    alleged=reply.headers.get('Content-Length')
                    if alleged and int(alleged)!=len(raw):raise ValueError('Truncated body')
                    obj=json.loads(raw); count=(obj.get('meta') or {}).get('found'); rows=obj['results']
                    if not isinstance(rows,list):raise ValueError('Results absent')
                    if len(rows)>=100 or isinstance(count,str) or type(count) is int and count!=len(rows):
                        proof['status']='incomplete_page'
                    else:
                        proof['status']='ok'; data=obj
    except (OSError,ValueError,URLError,HTTPException,KeyError,AttributeError,TypeError):
        proof['status']='transport_or_schema_failure'
    proof.update(requested_utc=when.isoformat(),received_utc=datetime.now(UTC).isoformat())
    return data,proof


def clock_check():
    try:
        info=subprocess.run([str(Path(os.environ['SystemRoot'])/'System32/w32tm.exe'),'/stripchart','/computer:time.windows.com',
                             '/dataonly','/samples:1'],text=True,capture_output=True,timeout=10,creationflags=0x08000000)
        offsets=re.findall(r'([+-]\d+[.,]\d+)s',info.stdout)
    except (OSError,subprocess.TimeoutExpired):return None
    if info.returncode!=0 or len(offsets)!=1:return None
    offset=float(offsets[0].replace(',','.'))
    return offset if abs(offset)<=2 else None


def credential():
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,'Environment') as key:
            value=winreg.QueryValueEx(key,'OPENAQ_API_KEY')[0]
            return value.strip() if isinstance(value,str) else ''
    except OSError:return ''


def storage_ok(base):
    entries=list(base.rglob('*'))
    stats=[p.lstat() for p in entries]
    # Refuse reparse points. Reserve enough for two bounded receipts, values and temporary writes.
    if any(getattr(s,'st_file_attributes',0)&0x400 for s in stats):raise ValueError('Unexpected storage reparse point')
    used=sum(s.st_size for p,s in zip(entries,stats,strict=True) if p.is_file())
    return used+512_000<=CAP and shutil.disk_usage(base).free>=2_000_000


def poll(base):
    now=datetime.now(UTC); slot=slot_of(now)
    if slot is None or (base/'final.json').exists() or not storage_ok(base):return
    label=f'{slot:03d}'; issue=START+slot*CADENCE; receipts=base/'receipts'; reservations=base/'claims'; receipt=receipts/(label+'.json')
    try:write(reservations/(label+'.json'),dict(slot=slot,attempt_started_utc=now.isoformat()),claim=True)
    except FileExistsError:return
    offset=clock_check(); key=credential()
    state=dict(slot=slot,issue_utc=issue.isoformat(),attempt_started_utc=now.isoformat(),clock_offset_seconds=offset)
    if offset is None or not key or slot_of(datetime.now(UTC))!=slot:
        write(receipt,dict(state,status='preflight_failed',http_attempted=False,configured_credential=bool(key)))
        return
    binding=receipts/'metadata.json'; metadata_claim=reservations/'metadata.json'
    if not metadata_claim.exists():
        try:write(metadata_claim,dict(slot=slot),claim=True)
        except FileExistsError:pass
        else:
            if slot_of(datetime.now(UTC))!=slot:
                write(binding,dict(status='slot_expired_no_request',sensor_verified=False)); return
            payload,proof=fetch(META_ROUTE,{'limit':100},key,META_LIMIT)
            try:bound=payload is not None and metadata_ok(payload)
            except (ValueError,TypeError,KeyError,AttributeError):bound=False
            write(binding,dict(proof,sensor_verified=bound,clock_offset_seconds=offset))
    if not binding.exists() or not read(binding).get('sensor_verified') or slot_of(datetime.now(UTC))!=slot:
        write(receipt,dict(state,status='binding_unavailable_or_slot_expired',http_attempted=False)); return
    end=issue.replace(minute=0); start=end-6*HOUR
    payload,proof=fetch(DATA_ROUTE,dict(datetime_from=start.isoformat(),datetime_to=end.isoformat(),limit=100),key,DATA_LIMIT)
    state.update(proof,http_attempted=True,start_utc=start.isoformat(),stop_utc=end.isoformat())
    if ts(proof['received_utc'])>=STOP or ts(proof['received_utc'])<ts(proof['requested_utc']):
        payload=None; state['status']='post_boundary_or_clock_regression'
    if payload is not None:
        masks,values,excluded=quarter_rows(payload,start)
        got=ts(proof['received_utc']); state.update(quarters=masks,records_returned=len(payload['results']),unmapped=excluded)
        ends=[ts(r['end_utc']) for r in masks if r['status']=='eligible']
        state['newest_age_seconds']=(got-max(ends)).total_seconds() if ends else None
        state['oldest_age_seconds']=(got-min(ends)).total_seconds() if ends else None
        if values:state['values_sha256']=write(base/'values'/(label+'.json'),
                                              dict(quarters_ug_m3=values,hourly_ug_m3=complete_hour_values(values,start)))
    write(receipt,state)


def hour_proofs(measurements):
    index={}; revisions=Counter(); last_revision={}
    for row in measurements:
        if row.get('status')!='ok' or 'quarters' not in row:continue
        lo,hi=ts(row['start_utc']),ts(row['stop_utc']); got=ts(row['received_utc']); asked=ts(row['requested_utc'])
        definitions={ts(q['end_utc']):q for q in row['quarters']}
        for q in row['quarters']:
            k=q['end_utc']; current=(q['status'],q['revision_sha256'])
            if k in last_revision and last_revision[k]!=current:revisions[(last_revision[k][0],current[0])]+=1
            last_revision[k]=current
        for d in range(1,7):
            end=lo+d*HOUR
            if START<end<=STOP and end<=hi:
                quarters=[definitions[end-j*QUARTER] for j in range(4)]
                index.setdefault(end,[]).append((row['slot'],asked,got,all(q['status']=='eligible' for q in quarters)))
    return index,{f'{k[0]}_to_{k[1]}':v for k,v in revisions.items()}


def quantiles(data):
    ordered=sorted(data)
    return {f'p{p}':ordered[round((len(ordered)-1)*p/100)] for p in (10,50,90)} if ordered else {}


def finalize(base):
    if datetime.now(UTC)<STOP:raise ValueError('Collection still open')
    if (base/'final.json').exists():return
    directory=base/'receipts'; meta=directory/'metadata.json'; data=[]; slots=[]; files={}; bytes_=0
    if meta.exists():
        raw=meta.read_bytes(); files['metadata.json']=hash_bytes(raw); bytes_+=json.loads(raw).get('bytes',0)
    for slot in range(SLOTS):
        name=f'{slot:03d}.json'; filename=directory/name
        if filename.exists():
            raw=filename.read_bytes(); row=json.loads(raw); files[name]=hash_bytes(raw)
            if row.get('slot')!=slot:raise ValueError('Receipt slot mismatch')
            if 'values_sha256' in row and hash_bytes((base/'values'/name).read_bytes())!=row['values_sha256']:
                raise ValueError('Values seal does not match')
            data.append(row); status=row['status']; bytes_+=row.get('bytes',0)
        else:status='interrupted_or_unrecorded' if (base/'claims'/name).exists() else 'no_task_receipt'
        slots.append(dict(slot=slot,issue_utc=(START+slot*CADENCE).isoformat(),status=status))
    index,revisions=hour_proofs(data); hours=[]; bracket=[]; whole_age=[]
    for n in range(1,169):
        end=START+n*HOUR; observations=index.get(end,[]); cutoff=end+HOUR
        successful=[r for r in observations if r[3]]; first=successful[0] if successful else None
        evidence=[r for r in observations if r[2]<=cutoff]; latest=evidence[-1] if evidence else None
        # Only adjacent successful queries bracket a first complete snapshot. The provider may sample anywhere in the request.
        lower=next((r[1] for r in observations if first and r[0]==first[0]-1 and not r[3]),None)
        if first:whole_age.append((first[2]-end).total_seconds())
        if lower and first:bracket.append((max(0,(lower-end).total_seconds()),(first[2]-end).total_seconds()))
        hours.append(dict(end_utc=end.isoformat(),first_complete_receipt_utc=first[2].isoformat() if first else None,
                          lower_bound_utc=max(end,lower).isoformat() if lower else None,observed_by_cutoff=bool(latest and latest[3]),
                          first_captured_by_cutoff=bool(first and first[2]<=cutoff),first_capture_lower_bound_absent=bool(first and lower is None),
                          cutoff_right_censored=cutoff>=STOP,warmup=n<=24))
    usable=[x for x in hours if not x['warmup']]; hits=sum(bool(x['first_complete_receipt_utc']) for x in usable)
    timely=sum(x['first_captured_by_cutoff'] for x in usable); asof=sum(x['observed_by_cutoff'] for x in usable)
    days=len({(ts(x['end_utc'])-QUARTER).date() for x in hours if x['first_complete_receipt_utc']})
    reservations=len(list((base/'claims').glob('*.json')))
    outcome=dict(start_utc=START.isoformat(),stop_utc=STOP.isoformat(),scheduled_slots=len(slots),attempt_reservations_upper_bound=reservations,
                 actual_recorded_gets=sum(bool(r.get('http_attempted')) for r in data)+int(meta.exists() and 'route' in read(meta)),
                 recorded_response_bytes=bytes_,poll_status=Counter(r['status'] for r in slots),source_coverage_days=days,
                 post_warmup_hours=len(usable),complete_hours=hits,first_captured_by_one_hour_cutoff=timely,available_as_of_one_hour_cutoff=asof,
                 right_censored_cutoffs=sum(x['cutoff_right_censored'] for x in usable),
                 observed_first_complete_age_seconds=quantiles(whole_age),bracketed_hours=len(bracket),
                 lower_bound_age_seconds=quantiles([b[0] for b in bracket]),upper_bound_age_seconds=quantiles([b[1] for b in bracket]),
                 snapshot_status_revisions=revisions,gate_passed=days>=6 and hits/len(usable)>=.8 and timely/len(usable)>=.8,
                 hours=hours,slots=slots,receipt_sha256=files)
    write(base/'final.json',outcome)


def safe_base():
    base=Path(os.environ['LOCALAPPDATA'])/LOCAL_ID
    if not base.is_dir() or base.resolve()!=base or 'onedrive' in str(base).casefold():raise ValueError('Unsynced storage path is unavailable')
    return base


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('readiness','poll','finalize','expire-values','expire-receipts'))
    parser.add_argument('--config-sha256',required=True)
    args=parser.parse_args(); base=safe_base(); config=admitted_config(base,args.config_sha256)
    if args.mode=='readiness':
        proof=dict(mode=args.mode,passed=storage_ok(base) and bool(credential()) and clock_check() is not None,
                   clock_utc=datetime.now(UTC).isoformat(),protocol_sha256=config['protocol_sha256'],open_aq_gets=0)
        write(base/'readiness.json',proof)
        if not proof['passed']:raise SystemExit(2)
    elif args.mode=='poll':poll(base)
    elif args.mode=='finalize':finalize(base)
    else:
        expiry=START+timedelta(days=30 if args.mode=='expire-values' else 180)
        if datetime.now(UTC)<expiry:raise ValueError('Retention date has not been reached')
        dirs=['values'] if args.mode=='expire-values' else ['values','receipts','claims']
        for name in dirs:
            for item in (base/name).iterdir():
                if re.fullmatch(r'(?:\d{3}|metadata)\.(?:json|part)',item.name) and item.is_file():item.unlink()
        if args.mode=='expire-receipts':(base/'final.json').unlink(missing_ok=True); (base/'final.part').unlink(missing_ok=True)


if __name__=='__main__':main()
