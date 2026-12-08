"""Acquire only the forecasts and verified monitoring archives in the V7.7 scope."""

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date, timedelta
from hashlib import md5
from itertools import product
import json
from pathlib import PurePosixPath
import re
import time
from urllib.parse import urlsplit
from zipfile import ZipFile

import requests

from .contract import digest
from .v76_ads import ads_session, asset_href, atomically, download, json_call, licence_check, sealed_scope, utcnow
from .v77_cams import OUT, private

PLAN = OUT/'V77_FRANCE_RETROSPECTIVE_PROTOCOL.json'
DATASET = 'cams-europe-air-quality-forecasts-optimised-at-observation-sites'


def dates(blocks):
    result = set()
    for start, end in blocks:
        lo, hi = date.fromisoformat(start), date.fromisoformat(end)
        result.update((lo+timedelta(days=day)).isoformat() for day in range((hi-lo).days+1))
    return result


def schedule(plan):
    valid = set().union(*(dates(block) for block in plan['dates'].values()))
    returned = set()
    for batch in plan['acquisition_batches']:
        days = [f'{i:02d}' for i in range(1,batch['days']+1)]
        panel = {'variable':['particulate_matter_2.5um'],'country':['france'],'type':['raw','mos_optimised'],
                 'leadtime_hour':['0-23','24-47'],'year':[batch['year']],'month':batch['months'],
                 'day':days,'include_station_metadata':'yes'}
        cycle = {'-'.join(parts) for parts in product(panel['year'],panel['month'],days)}
        if returned & cycle or cycle-valid:
            raise ValueError('Forecast batch broadens or overlaps the registered scope')
        returned |= cycle
        yield panel, cycle
    if returned!=valid or len(valid)!=243:
        raise ValueError('Forecast batch ledger does not cover the registered cohort')


def vetted_receipt(path,directory,pin):
    note = json.loads(path.read_bytes())
    if note['protocol_sha256']!=pin:
        raise ValueError('Saved results belong to a different protocol')
    if 'sha256' in note:
        file = directory/note['file']
        if file.parent!=directory or digest(file)!=note['sha256'] or file.stat().st_size!=note['bytes']:
            raise ValueError('Immutable acquisition payload differs')
    return note


def completed_zip(session,url,path,cap):
    """Resume a completed provider job's partial ZIP against its server representation."""
    part=path.with_suffix(path.suffix+'.part')
    prefix=part.stat().st_size if part.exists() else 0
    if not prefix:
        return download(session,url,path,cap)
    with session.head(url,headers={'Accept-Encoding':'identity'},timeout=(10,35),allow_redirects=False) as head:
        length=int(head.headers.get('Content-Length','0'))
        etag=head.headers.get('ETag')
        supported=head.status_code==200 and bool(etag) and 0<prefix<length<=cap
    if not supported:
        result=download(session,url,path,cap)
        return dict(result,interrupted_prefix_bytes=prefix,reused_prefix_bytes=0)
    overlap=min(65536,prefix)
    start=prefix-overlap
    with session.get(url,headers={'Accept-Encoding':'identity','If-Match':etag,'Range':f'bytes={start}-'},
                     timeout=(15,60),stream=True,allow_redirects=False) as response:
        if response.status_code==200:
            supported=False
        elif (response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{length-1}/{length}'
                or response.headers.get('ETag')!=etag):
            raise ValueError('ADS partial range does not match the saved result representation')
        else:
            with part.open('rb') as current:
                current.seek(start)
                known=current.read(overlap)
            returned=response.raw.read(overlap)
            if returned!=known:
                raise ValueError('ADS partial archive prefix differs from the provider result')
            size=prefix
            with part.open('ab') as stream:
                for data in response.iter_content(65536):
                    size+=len(data)
                    if size>length:
                        raise ValueError('Range response exceeds the pinned asset')
                    stream.write(data)
    if not supported:
        result=download(session,url,path,cap)
        return dict(result,interrupted_prefix_bytes=prefix,reused_prefix_bytes=0)
    if size!=length:
        raise ValueError('Ranged asset is still incomplete')
    object_md5=md5(part.read_bytes(),usedforsecurity=False).hexdigest()
    with ZipFile(part) as archive:
        if sum(item.file_size for item in archive.infolist())>110_000_000 or archive.testzip() is not None:
            raise ValueError('Resumed result failed ZIP inventory or integrity checks')
    part.replace(path)
    return dict(bytes=length,sha256=digest(path),asset_received_utc=utcnow(),interrupted_prefix_bytes=prefix,
                reused_prefix_bytes=prefix,range_body_bytes=length-start,zip_crc_verified=True,
                etag_equals_content_md5=(etag.strip('"').lower()==object_md5))


def observation_urls(station_ids):
    directory = private()
    inv_path = directory/'eea_verified_PM25_inventory.csv'
    pub = json.loads((OUT/'V77_EEA_INVENTORY.json').read_bytes())
    _, seal = sealed_scope(OUT/'V77_EEA_INVENTORY_SCOPE.json')
    if pub['scope_sha256']!=seal or digest(inv_path)!=pub['sha256']:
        raise ValueError('EEA file listing differs')
    files = {f'SPO-{site}_6001.parquet':site for site in station_ids}
    urls = {}
    with inv_path.open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.reader(stream):
            for value in row:
                uri = urlsplit(value)
                basename = PurePosixPath(uri.path).name
                if basename not in files:
                    continue
                if (uri.scheme!='https' or not uri.hostname or not uri.hostname.endswith('.blob.core.windows.net')
                        or uri.username or uri.path!=f'/airquality-p-e1a/FR/{basename}'):
                    raise ValueError('Expected EEA verified public blob endpoint')
                key = files[basename]
                if key in urls:
                    raise ValueError('Sampling point does not have a unique verified archive')
                urls[key] = value
    if set(urls)!=set(station_ids):
        raise ValueError('Verified sampling point is missing')
    return urls


def observations(plan,pin):
    directory = private()
    stations = plan['stations']['south']+plan['stations']['north']
    urls = observation_urls(stations)
    headers = json.loads((OUT/'V77_EEA_OBJECT_HEADERS.json').read_bytes())
    if any(headers[s]['http']!=200 or not headers[s]['etag'] or headers[s]['bytes']<=0 for s in stations):
        raise ValueError('Missing EEA version and length pin')
    if sum(headers[s]['bytes'] for s in stations)>plan['download_limits']['maximum_EEA_body_bytes']:
        raise ValueError('EEA archive budget exceeded')

    def acquire(site):
        output = OUT/f'V77_EEA_{site}.json'
        if output.exists():
            return vetted_receipt(output,directory,pin)
        original = headers[site]
        payload=directory/f'{site}_E1a_PM25.parquet'
        with requests.Session() as session:
            session.auth=lambda req:req
            session.headers['If-Match']=original['etag']
            note=download(session,urls[site],payload,original['bytes'])
        if note['bytes']!=original['bytes']:
            raise ValueError('EEA body length differs from pinned version')
        note.update(protocol_sha256=pin,station=site,file=payload.name,etag=original['etag'],
                    reported_release_vintage=original['last_modified'])
        atomically(output,note)
        return note

    with ThreadPoolExecutor(max_workers=3) as workers:
        return list(workers.map(acquire,stations))


def forecasts(plan,pin,wait_per_batch):
    gate = json.loads((OUT/'V77_FRANCE_RETROSPECTIVE_GATE.json').read_bytes())
    if gate['protocol_sha256']!=pin or gate['status']!='PASS_RETROSPECTIVE_E1A_HOURLY':
        raise ValueError('The retrospective observation gate must pass before forecast acquisition')
    for path, expected in gate['evidence_sha256'].items():
        if (OUT/path).parent!=OUT or digest(OUT/path)!=expected:
            raise ValueError('Retrospective qualification evidence differs')
    batches = list(schedule(plan))
    directory = private()
    cap = plan['download_limits']['per_forecast_zip_bytes']
    if len(batches)*cap+plan['download_limits']['maximum_EEA_body_bytes']>plan['download_limits']['combined_total_bytes']:
        raise ValueError('Worst-case batch sizes exceed the total acquisition budget')
    end = time.monotonic()+wait_per_batch
    received = []
    session, token = ads_session()
    with session:
        access=licence_check(session,token)
        for index,(request,cycle) in enumerate(batches,1):
            stem=f'FRANCE_BATCH_{index}'
            result = OUT/f'V77_{stem}.json'
            if result.exists():
                existing=vetted_receipt(result,directory,pin)
                received.append(existing)
                if existing['status']!='DOWNLOADED':
                    break
                continue
            handle=directory/f'{stem}_job.json'
            if handle.exists():
                job=json.loads(handle.read_bytes())
                if job['protocol_sha256']!=pin:
                    raise ValueError('Existing request belongs to another protocol')
            else:
                claim=directory/f'{stem}_submission.claim'
                with claim.open('x',encoding='ascii') as reserved:
                    reserved.write(pin+'\n')
                started=utcnow()
                http, payload=json_call(session,f'/retrieve/v1/processes/{DATASET}/execution',token,{'inputs':request})
                job_id=payload.get('jobID') or payload.get('job_id')
                if http!=201 or not isinstance(job_id,str) or not re.fullmatch(r'[A-Za-z0-9-]{12,80}',job_id):
                    failure=dict(status='SUBMISSION_UNVERIFIED',http=http,protocol_sha256=pin,index=index)
                    atomically(result,failure)
                    received.append(failure)
                    break
                job=dict(job_id=job_id,protocol_sha256=pin,submitted_utc=started)
                atomically(handle,job)
            route=f'/retrieve/v1/jobs/{job["job_id"]}'
            while True:
                http,payload=json_call(session,route,token)
                state=payload.get('status')
                proof=dict(protocol_sha256=pin,dataset=DATASET,index=index,cycles=len(cycle),
                           submitted_utc=job['submitted_utc'],last_polled_utc=utcnow(),licence=access,http=http)
                if http==200 and state in ('successful','succeeded','completed'):
                    code,values=json_call(session,route+'/results',token)
                    if code!=200:
                        raise ValueError(f'ADS result returned HTTP {code}')
                    path=directory/f'{stem}.zip'
                    proof.update(completed_zip(session,asset_href(values),path,cap),
                                 status='DOWNLOADED',file=path.name)
                    atomically(result,proof)
                    break
                if http==200 and state in ('rejected','failed','cancelled','dismissed','canceled'):
                    ts,receipt=json_call(session,route+'/receipt',token)
                    diagnostic=str(receipt.get('traceback',''))
                    reason='DATASET_QUEUE_LIMIT' if 'Maximum number queued requests' in diagnostic else 'PROVIDER_TERMINATION'
                    proof.update(status='FAILED',reason=reason,diagnostic_http=ts)
                    atomically(result,proof)
                    break
                if time.monotonic()>=end or http!=200:
                    proof.update(status='PENDING',provider_state=state if state in ('accepted','running','queued') else None)
                    atomically(OUT/f'V77_{stem}_LAST_POLL.json',proof)
                    break
                time.sleep(10)
            received.append(proof)
            if proof['status']!='DOWNLOADED':
                break
    return received


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('observations','forecasts'))
    cli.add_argument('--wait-seconds',type=int,default=150)
    args=cli.parse_args()
    plan,pin=sealed_scope(PLAN)
    try:
        if args.mode=='observations':
            print(json.dumps({'verified_observation_asset_bytes':sum(row['bytes'] for row in observations(plan,pin))}))
        else:
            print(json.dumps([{k:v for k,v in row.items() if k in ('index','status','reason','bytes','cycles','provider_state')}
                              for row in forecasts(plan,pin,args.wait_seconds)]))
    except (requests.RequestException,OSError,ValueError,KeyError) as exc:
        print(json.dumps({'status':'RECOVERABLE_ACQUISITION_INTERRUPTION','exception_type':type(exc).__name__}))
        raise SystemExit(2)
