"""Capped CPCB historical source recovery and independent clock evidence."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import UTC, datetime, timedelta, timezone
from hashlib import sha256
import io
import json
from math import isfinite
import os
from pathlib import Path
import re
from time import perf_counter
from urllib.parse import parse_qs, urlsplit
from concurrent.futures import ThreadPoolExecutor

import requests

from .contract import digest
from .v6_surface_pilot import write_csv, write_json
from .v67_short import V65_CACHE, cache_index, qc_station_month, rows
from .v72_diagnostics import OUT


BASE='https://airquality.cpcb.gov.in/caaqms-common/dataRepository'
STORE=Path(os.environ['LOCALAPPDATA'])/'AirQAstra/V7-2-Native-Eligibility'
HOUR=timedelta(hours=1)
QUARTER=HOUR/4
IST=timezone(timedelta(hours=5,minutes=30))
CAP=5_400_000


def schema():
    path=OUT/'V72_NATIVE_DATA_SCOPE.json'
    if digest(path)!=path.with_suffix('.sha256').read_text().strip():raise ValueError('Native data scope hash changed')
    return json.loads(path.read_bytes())


def station_file(task):
    site,label,year,known=task; tic=perf_counter()
    path=STORE/f'{site}_{year}.csv'; record=path.with_suffix('.receipt.json')
    if record.exists():
        proof=json.loads(record.read_bytes())
        if proof.get('sha256') and digest(path)!=proof['sha256']:raise ValueError('CPCB file hash changed')
        return proof
    entry=dict(site=site,year=year,requests=[],status='unavailable')
    expected=f'/Raw_data/15Min/{year}/{site}_15Min.csv'

    def request(method,route,cap,**kwargs):
        with requests.request(method,BASE+route,allow_redirects=False,stream=True,timeout=(10,21),
                              headers={'Accept-Encoding':'identity'},**kwargs) as response:
            declared=response.headers.get('Content-Length')
            if declared and int(declared)>cap:body=b''
            else:body=response.raw.read(cap,decode_content=False)
            entry['requests'].append(dict(route=route.split('?')[0],http=response.status_code,
                body_bytes=len(body),body_sha256=sha256(body).hexdigest(),
                retrieved_utc=datetime.now(UTC).isoformat(),declared_bytes=declared))
            if response.status_code!=200 or len(body)>=cap or not body or declared and len(body)!=int(declared):
                raise ValueError('Status, ceiling or body length gate failed')
            return body

    try:
        if not known:
            q=dict(station_id=site,station_name=label,state='Tamil Nadu',city='Chennai',dataType='raw',frequency='15M',year=str(year))
            catalogue=json.loads(request('POST','/file-path',16000,json=q))
            known=catalogue['data'] if catalogue.get('status')=='success' else []
        matched=[x for x in known if x.get('filepath')==expected and str(x.get('year'))==str(year)]
        if len(matched)!=1:raise ValueError('Station-year file identity not established')
        token=request('GET','/get-download-link',4096,params={'file_name':expected}).strip()
        if not re.fullmatch(rb'[A-Za-z0-9%+/=_-]+',token):raise ValueError('Unexpected download receipt shape')
        raw=request('GET','/download-excel-fileEnc?file_name='+token.decode('ascii'),CAP)
        if raw.lstrip().startswith((b'<',b'{')):raise ValueError('Not a CSV body')
        tmp=path.with_suffix('.part'); tmp.write_bytes(raw); tmp.replace(path)
        entry.update(status='saved',sha256=digest(path),provider_path=expected)
    except (OSError,requests.RequestException,KeyError,TypeError,ValueError) as exc:
        entry.update(error_type=type(exc).__name__)
    entry['seconds']=perf_counter()-tic
    write_json(record,entry)
    return entry


def acquire():
    limits=schema(); STORE.mkdir(parents=True,exist_ok=True)
    proof=json.loads((OUT/'V72_PUBLIC_RECOVERY_RECEIPTS.json').read_bytes())
    lookup={int(x['source'][-4:]):x.get('file_entries',[]) for x in proof if x['source'].startswith('CPCB_JSON_')}
    tasks=[(site,n,y,lookup.get(y) if site=='site_5361' else None) for site,n in limits['stations'].items() for y in limits['years']]
    with ThreadPoolExecutor(3) as ex: completed=list(ex.map(station_file,tasks))
    body_bytes=sum(item['body_bytes'] for r in completed for item in r['requests'])
    if body_bytes>32_500_000:raise ValueError('CPCB total payload cap exceeded')
    write_json(OUT/'V72_NATIVE_ACQUISITION.json',dict(files=completed,body_bytes=body_bytes))


def read_native(raw,year):
    try:text=raw.decode('utf-8-sig')
    except UnicodeDecodeError:text=raw.decode('cp1252')
    reader=csv.DictReader(io.StringIO(text))
    col=[k for k in (reader.fieldnames or ()) if k.replace('μ','µ').strip() in {'PM2.5 (µg/m³)','PM2.5 (ug/m3)','PM2.5 (µg/m3)'}]
    if len(col)!=1 or 'Timestamp' not in reader.fieldnames:raise ValueError('PM2.5 or timestamp header differs')
    output={}; seen=set(); issues=Counter()
    for r in reader:
        stamp=datetime.fromisoformat(r['Timestamp'].strip())
        if stamp.year!=year or stamp.tzinfo is not None or stamp.minute%15 or stamp.second or stamp.microsecond:
            raise ValueError('Outside station/year quarter grid')
        t=stamp.replace(tzinfo=IST).astimezone(UTC)
        if t in seen:
            issues['duplicate']+=1; output.pop(t,None); continue
        seen.add(t)
        try:value=float(r[col[0]])
        except (ValueError,TypeError):
            issues['missing']+=1; continue
        if not isfinite(value) or value<0:issues['invalid']+=1
        else:output[t]=value
    return output,issues,len(seen)


def aggregate(native,shift):
    q={k+shift:v for k,v in native.items()}
    hours={}; dynamic=0
    for end in q:
        if end.minute!=30:continue  # A full IST clock hour ends at UTC :30.
        values=[q.get(end-j*QUARTER) for j in range(4)]
        if any(v is None for v in values):continue
        hours[end]=sum(values)/4
        dynamic+=max(values)-min(values)>.02
    return q,hours,dynamic


def references(sites,years):
    values=defaultdict(dict)
    for path,meta in cache_index(V65_CACHE/'xkdr').values():
        if '/v1/measurements?' not in meta['url']:continue
        query=parse_qs(urlsplit(meta['url']).query)
        site,=query['station']; year,month=map(int,query['start'][0][:7].split('-'))
        if site not in sites or year not in years or month not in (1,4,7,10):continue
        if digest(path)!=meta['sha256']:raise ValueError('Frozen reference hash differs')
        hours,_,_=qc_station_month(rows(path.read_bytes()),site)
        values[site,year].update(hours)
    return values


def validate():
    scope=schema(); ref=references(scope['stations'],scope['years'])
    cohort=json.loads((OUT/'V72_NATIVE_ACQUISITION.json').read_bytes()); metrics=[]; gates={}
    for r in cohort['files']:
        site,y=r['site'],r['year']; key=f'{site}/{y}'
        if r['status']!='saved':
            gates[key]=dict(clock_verified=False,status=r['status']); continue
        path=STORE/f'{site}_{y}.csv'
        if digest(path)!=r['sha256']:raise ValueError('Cached CPCB payload differs')
        try:a,quality,total=read_native(path.read_bytes(),y)
        except (ValueError,KeyError,TypeError) as exc:
            gates[key]=dict(clock_verified=False,status='native_schema_failed',reason=str(exc)); continue
        arms={}
        for label,shift in [('period_start',QUARTER),('period_end',timedelta())]:
            q,h,dynamic=aggregate(a,shift)
            ref_hours=ref[site,y]; overlap=sorted(h.keys()&ref_hours.keys())
            same=[abs(h[k]-ref_hours[k])<=.02 for k in overlap]
            agreement=sum(same)/len(same) if same else 0
            arms[label]=(agreement,len(overlap),dynamic,any(k.month<=6 for k in overlap) and any(k.month>6 for k in overlap))
            metrics.append(dict(site=site,year=y,interpretation=label,rows=total,valid_quarters=len(q),
                                duplicate_records=quality['duplicate'],complete_hours=len(h),nonconstant_hours=dynamic,
                                matched_reference_hours=len(overlap),exact_agreement=agreement,
                                mean_abs_clock_value_difference=sum(abs(h[k]-ref_hours[k]) for k in overlap)/len(overlap) if overlap else None))
        lead,runner=sorted(arms,key=lambda q:arms[q][0],reverse=True)
        a0,n0,d0,halves=arms[lead]
        verified=n0>=300 and a0>=.75 and a0-arms[runner][0]>=.15 and d0>=500 and halves and not quality['duplicate']
        gates[key]=dict(clock_verified=verified,clock=lead if verified else None,status='eligible' if verified else 'clock_or_support_failed')
    if metrics:write_csv(OUT/'V72_NATIVE_CLOCK_COMPARISON.csv',metrics)
    write_json(OUT/'V72_NATIVE_DATA_GATE.json',gates)
    print(json.dumps(gates),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('stage',choices=('acquire','validate')); a=parser.parse_args()
    acquire() if a.stage=='acquire' else validate()
