"""Bounded ADS retrieval with resumable jobs and credential-free public receipts."""

import argparse
from datetime import UTC, datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time
from urllib.parse import urlsplit

import requests
import yaml

from .contract import ROOT, digest


OUT = ROOT / 'experiments/AIRQ_ASTRA_V7_6_ACQUISITION_20261204'
API = 'https://ads.atmosphere.copernicus.eu/api'


def utcnow():
    return datetime.now(UTC).isoformat()


def private():
    root = Path(os.environ['LOCALAPPDATA']) / 'AirQAstra/V7-6-Private'
    if root.resolve() != root or root.is_relative_to(ROOT) or not root.is_dir() or 'onedrive' in str(root).casefold():
        raise ValueError('Protected unsynced acquisition directory unavailable')
    return root


def ads_session():
    config = yaml.safe_load((Path.home()/'.adsapirc').read_text(encoding='utf-8-sig'))
    token = config.get('key')
    if str(config.get('url','')).rstrip('/') != API or type(token) is not str or not token or ':' in token:
        raise ValueError('Expected a locally configured ADS personal token and the official HTTPS API')
    session = requests.Session()
    session.auth = lambda request: request
    return session, {'PRIVATE-TOKEN':token}


def atomically(path, payload):
    temp = path.with_suffix(path.suffix+'.part')
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    temp.replace(path)


def json_call(session, path, token, inputs=None):
    mode = 'GET' if inputs is None else 'POST'
    with session.request(mode, API+path, headers={**token,'Accept':'application/json'},
                         json=inputs, timeout=(12,35), allow_redirects=False, stream=True) as response:
        content = response.raw.read(2_000_001, decode_content=True)
        if len(content)>2_000_000:
            raise ValueError('Response exceeds metadata cap')
        try:
            parsed = json.loads(content)
        except ValueError:
            parsed = {}
        return response.status_code, parsed


def licence_check(session, auth):
    status, body = json_call(session, '/profiles/v1/account/licences', auth)
    ids = {r['id']:r['revision'] for r in body.get('licences',[]) if isinstance(r,dict) and 'id' in r}
    cc_by = ids.get('cc-by')
    if status!=200 or not cc_by:
        raise ValueError(f'ADS identity or licence failed preflight (HTTP {status}, CC BY accepted={bool(cc_by)})')
    return {'authenticated_http_status':status,'cc_by_revision':cc_by,'ads_terms_revision':ids.get('terms-of-use-ads')}


def sealed_scope(scope_path):
    wanted = scope_path.with_suffix('.sha256').read_text('ascii').strip()
    if digest(scope_path)!=wanted:
        raise ValueError('Request scope seal differs')
    return json.loads(scope_path.read_bytes()), wanted


def asset_href(data):
    hrefs = [r.get('href') for r in data.get('links',[]) if r.get('rel') in ('data','download','enclosure')]
    asset = data.get('asset',{})
    if isinstance(asset,dict):
        value = asset.get('value',asset)
        if isinstance(value,dict):
            hrefs.insert(0,value.get('href'))
    for href in hrefs:
        if not href:
            continue
        u = urlsplit(href)
        if u.scheme=='https' and u.hostname and not u.username and not u.password:
            return href
    raise ValueError('No HTTPS data asset returned')


def download(session, href, path, cap):
    temp = path.with_suffix(path.suffix+'.part')
    total, h = 0, sha256()
    with session.get(href, stream=True, timeout=(15,60), allow_redirects=False) as response:
        if response.status_code!=200:
            raise ValueError(f'Asset retrieval returned HTTP {response.status_code}')
        size = response.headers.get('Content-Length')
        if size and int(size)>cap:
            raise ValueError('ADS output exceeds the registered byte cap')
        with temp.open('wb') as stream:
            for chunk in response.iter_content(65536):
                total += len(chunk)
                if total>cap:
                    raise ValueError('ADS stream exceeds the registered byte cap')
                h.update(chunk)
                stream.write(chunk)
        if not total or (size and total!=int(size)):
            raise ValueError('ADS result was incomplete')
    temp.replace(path)
    return dict(bytes=total,sha256=h.hexdigest(),asset_received_utc=utcnow())


def submit_or_resume(stem, wait_seconds, retry=False):
    scope, pin = sealed_scope(OUT/f'V76_{stem}_SCOPE.json')
    data_dir = private()
    dataset = scope['dataset']
    if not re.fullmatch(r'[a-z0-9-]+',dataset):
        raise ValueError('Unexpected ADS dataset name')
    final = OUT/f'V76_{stem}_ACQUISITION.json'
    suffix = ''
    if retry:
        prior_result = json.loads(final.read_bytes())
        if prior_result.get('reason')!='DATASET_QUEUE_LIMIT' or prior_result['scope_sha256']!=pin:
            raise ValueError('Only a previously rejected, unchanged queue-limited request may be retried')
        suffix = '_RETRY'
        final = OUT/f'V76_{stem}{suffix}_ACQUISITION.json'
    local = data_dir/f'{stem}{suffix}_job.json'
    output = data_dir/f'{stem}{scope.get("extension",".zip")}'
    if final.exists():
        proof = json.loads(final.read_bytes())
        if proof.get('sha256') and digest(output)!=proof['sha256']:
            raise ValueError('Previously admitted output differs')
        return proof
    session, auth = ads_session()
    with session:
        access = licence_check(session,auth)
        proof = dict(dataset=dataset,scope_sha256=pin,licence=access)
        if local.exists():
            prior = json.loads(local.read_bytes())
            if prior['scope_sha256']!=pin:
                raise ValueError('Previously submitted job scope differs')
            job_id = prior['job_id']
            proof.update(submitted_utc=prior['submitted_utc'],submit_http_status=prior['submit_http_status'])
        else:
            start = utcnow()
            code, body = json_call(session,f'/retrieve/v1/processes/{dataset}/execution',auth,{'inputs':scope['request']})
            job_id = body.get('jobID') or body.get('job_id') or body.get('id')
            proof.update(submitted_utc=start,submit_http_status=code)
            if not isinstance(job_id,str) or not re.fullmatch(r'[A-Za-z0-9-]{12,80}',job_id):
                kind = str(body.get('type','')).rsplit('/',1)[-1]
                proof.update(status='SUBMISSION_REJECTED',error_kind=kind if re.fullmatch(r'[A-Za-z0-9_-]+',kind) else None)
                atomically(final,proof)
                return proof
            atomically(local,dict(**proof,job_id=job_id))
        end = time.monotonic()+wait_seconds
        while True:
            code, body = json_call(session,f'/retrieve/v1/jobs/{job_id}',auth)
            status = body.get('status')
            proof.update(last_poll_utc=utcnow(),poll_http_status=code)
            if status in ('successful','succeeded','completed'):
                break
            if status in ('failed','rejected','dismissed','canceled','cancelled'):
                rr, job_receipt = json_call(session,f'/retrieve/v1/jobs/{job_id}/receipt',auth)
                returned = job_receipt.get('traceback','')
                reason = ('DATASET_QUEUE_LIMIT' if 'Maximum number queued requests' in str(returned)
                          else 'UNAVAILABLE_FIELDS' if 'no data' in str(returned).lower()
                          else 'UNCLASSIFIED_PROVIDER_REJECTION')
                proof.update(status='JOB_FAILED',server_status=status,provider_receipt_http_status=rr,
                             reason=reason,completed_utc=body.get('finished'))
                atomically(final,proof)
                return proof
            if time.monotonic()>=end or code!=200:
                pending = dict(**proof,status='IN_PROGRESS',
                               server_status=status if status in ('accepted','running','queued') else None)
                atomically(OUT/f'V76_{stem}{suffix}_LAST_POLL.json',pending)
                return pending
            time.sleep(min(10,max(0,end-time.monotonic())))
        code, result = json_call(session,f'/retrieve/v1/jobs/{job_id}/results',auth)
        if code!=200:
            raise ValueError(f'Finished ADS job result returned HTTP {code}')
        met = download(session,asset_href(result),output,scope['download_limit_bytes'])
        proof.update(status='DOWNLOADED',completed_utc=body.get('finished'),result_http_status=code,**met)
        atomically(final,proof)
        return proof


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stem',choices=('POINT','GLOBAL_SURFACE','GLOBAL_PROFILE','REGIONAL'))
    p.add_argument('--wait-seconds',type=int,default=30)
    p.add_argument('--retry-rejected',action='store_true')
    args = p.parse_args()
    try:
        print(json.dumps(submit_or_resume(args.stem,args.wait_seconds,args.retry_rejected)))
    except (requests.RequestException,OSError,ValueError,KeyError,TypeError) as exc:
        print(json.dumps({'status':'CLIENT_ERROR','exception_type':type(exc).__name__}))
        raise SystemExit(2)
