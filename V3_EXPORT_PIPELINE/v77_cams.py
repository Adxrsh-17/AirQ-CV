"""Resume pinned CAMS jobs and write new receipts without editing V7.6 artifacts."""

import argparse
import json
import os
from pathlib import Path
import re
import time

from .contract import ROOT, digest
from .v76_ads import (
    OUT as V76, ads_session, asset_href, atomically, download, json_call,
    licence_check, private as predecessor_private, sealed_scope, utcnow,
)

OUT = ROOT/'experiments/AIRQ_ASTRA_V7_7_CAMS_QUALIFICATION_20261204'


def private():
    directory = Path(os.environ['LOCALAPPDATA'])/'AirQAstra/V7-7-Private'
    if not directory.is_dir() or directory.resolve()!=directory or 'onedrive' in str(directory).casefold():
        raise ValueError('Expected the provisioned protected directory')
    return directory


def original_surface_handle(scope_hash):
    recorded = json.loads((V76/'V76_GRIDDED_STATUS.json').read_bytes())['GLOBAL_SURFACE']['retry']
    proof = json.loads((predecessor_private()/'GLOBAL_SURFACE_RETRY_job.json').read_bytes())
    if (proof['scope_sha256']!=scope_hash or recorded['scope_sha256']!=scope_hash
            or proof['submitted_utc']!=recorded['submitted_utc'] or recorded['submit_http_status']!=201):
        raise ValueError('Saved global surface job does not match the V7.6 record')
    if not re.fullmatch(r'[A-Za-z0-9-]{12,80}',proof['job_id']):
        raise ValueError('Invalid saved job identifier')
    return proof


def recover(stem, wait):
    scope, pin = sealed_scope(V76/f'V76_{stem}_SCOPE.json')
    directory = private()
    receipt = OUT/f'V77_{stem}_ACQUISITION.json'
    payload = directory/f'{stem}{scope["extension"]}'
    if receipt.exists():
        proof = json.loads(receipt.read_bytes())
        if proof.get('bytes') and (proof['sha256']!=digest(payload) or proof['bytes']!=payload.stat().st_size):
            raise ValueError('Downloaded asset failed its saved digest')
        return proof
    session, auth = ads_session()
    with session:
        licence = licence_check(session,auth)
        if stem=='GLOBAL_SURFACE':
            job = original_surface_handle(pin)
        else:
            initial = json.loads((V76/'V76_GLOBAL_PROFILE_ACQUISITION.json').read_bytes())
            surface = OUT/'V77_GLOBAL_SURFACE_ACQUISITION.json'
            if initial['scope_sha256']!=pin or initial['reason']!='DATASET_QUEUE_LIMIT':
                raise ValueError('Profile retry is outside the registered scope')
            if not surface.exists():
                return {'state':'DEFERRED_WHILE_SAME_DATASET_QUEUE_ACTIVE','scope_sha256':pin}
            handle = directory/'GLOBAL_PROFILE_RETRY_job.json'
            if handle.exists():
                job = json.loads(handle.read_bytes())
            else:
                # Keep an exclusive reservation on uncertain submission outcomes.
                claim = directory/'GLOBAL_PROFILE_RETRY_SUBMISSION.claim'
                with claim.open('x',encoding='ascii') as stream:
                    stream.write(pin+'\n')
                submitted = utcnow()
                code, body = json_call(session,f'/retrieve/v1/processes/{scope["dataset"]}/execution',
                                       auth,{'inputs':scope['request']})
                job_id = body.get('jobID') or body.get('job_id') or body.get('id')
                if code!=201 or not isinstance(job_id,str) or not re.fullmatch(r'[A-Za-z0-9-]{12,80}',job_id):
                    result = dict(state='PROFILE_SUBMISSION_UNVERIFIED',submit_http_status=code,
                                  submitted_utc=submitted,scope_sha256=pin)
                    atomically(receipt,result)
                    return result
                job = dict(job_id=job_id,scope_sha256=pin,submitted_utc=submitted,submit_http_status=code)
                atomically(handle,job)
            if job['scope_sha256']!=pin:
                raise ValueError('Profile retry scope differs')
        proof = dict(scope_sha256=pin,dataset=scope['dataset'],submitted_utc=job['submitted_utc'],
                     licence=licence,duplicate_surface_posts=0,
                     local_CDS_configuration_present=(Path.home()/'.cdsapirc').is_file())
        until = time.monotonic()+wait
        count = 0
        while True:
            count += 1
            endpoint = f'/retrieve/v1/jobs/{job["job_id"]}'
            status, body = json_call(session,endpoint,auth)
            state = body.get('status')
            proof.update(last_poll_utc=utcnow(),job_http_status=status,polls_this_execution=count,
                         completed_utc=body.get('finished'))
            if status==200 and state in ('successful','succeeded','completed'):
                response, result = json_call(session,endpoint+'/results',auth)
                if response!=200:
                    raise ValueError(f'ADS results HTTP {response}')
                proof.update(download(session,asset_href(result),payload,scope['download_limit_bytes']),
                             state='DOWNLOADED',file=payload.name)
                atomically(receipt,proof)
                return proof
            if status==200 and state in ('failed','rejected','dismissed','cancelled','canceled'):
                rr, diagnostic = json_call(session,endpoint+'/receipt',auth)
                message = str(diagnostic.get('traceback','')).lower()
                proof.update(state=state.upper(),diagnostic_http_status=rr,
                             reason=('DATASET_QUEUE_LIMIT' if 'maximum number queued requests' in message
                                     else 'NO_DATA' if 'no data' in message else 'OTHER_PROVIDER_TERMINATION'))
                atomically(receipt,proof)
                return proof
            proof['state'] = state.upper() if state in ('accepted','running','queued') else 'STATUS_UNAVAILABLE'
            remaining = until-time.monotonic()
            if remaining<=0 or status!=200:
                atomically(OUT/f'V77_{stem}_LAST_POLL.json',proof)
                return proof
            time.sleep(min(20,remaining))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stem',choices=('GLOBAL_SURFACE','GLOBAL_PROFILE'))
    parser.add_argument('--wait-seconds',type=int,default=0)
    arguments=parser.parse_args()
    try:
        print(json.dumps(recover(arguments.stem,arguments.wait_seconds)))
    except (OSError,ValueError,KeyError,RuntimeError) as exc:
        print(json.dumps({'state':'LOCAL_RECOVERY_ERROR','exception_type':type(exc).__name__}))
        raise SystemExit(2)
