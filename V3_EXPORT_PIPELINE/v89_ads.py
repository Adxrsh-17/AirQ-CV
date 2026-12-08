"""Recover the original V8.8 ADS job while keeping its sealed artefacts unchanged."""

import argparse
from datetime import UTC,datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from time import monotonic,sleep

from .contract import ROOT
from .v76_ads import API,ads_session,asset_href,atomically,sealed_scope
from .v76_qualification import checked_asset
from .v80_acquire import Budget,retain
from .v84_acquire import READY,TERMINAL,call,left
from .v88_ads import DATASET,inputs
from .v88_scope import OUT as V88,SCOPE,private as private88

OUT=ROOT/'experiments/AIRQ_ASTRA_V8_9_RECOVERY_20261207'


def load(path):
    return json.loads(path.read_bytes())


def private():
    root=Path(os.environ['LOCALAPPDATA'])/'AirQAstra/V8-9-Private'
    root.mkdir(parents=True,exist_ok=True)
    if root.resolve()!=root or root.is_relative_to(ROOT) or 'onedrive' in str(root).casefold():
        raise ValueError('Unsynced local store required')
    return root


def verify_job(saved,expected,key):
    if saved['scope_sha256']!=expected or not re.fullmatch('[A-Za-z0-9-]{12,80}',saved[key]):
        raise ValueError('Saved job identity differs from the admitted scope')
    return saved[key]


def resolve(session,auth,budget,limits,old,kind,deadline,ident,receipt_name=None):
    route=API+'/retrieve/v1/jobs/'+ident
    receipt=OUT/(receipt_name or f'V89_ADS_{kind.upper()}_RECEIPT.json')
    state=dict(state='PENDING',scope_sha256=budget.pin,
               v88_scope_sha256=old['scope_sha256'],job_id_sha256=sha256(ident.encode()).hexdigest())
    while left(limits,budget,kind)[0]>=3 and monotonic()+52<deadline:
        meta,data=call(session,limits,budget,kind,'saved job status',route,350000,deadline,auth)
        outcome=json.loads(data).get('status')
        state.update(provider_state=outcome,http=meta['code'],checked_utc=meta['received_utc'])
        if outcome in READY:
            response,data=call(session,limits,budget,kind,'original result manifest',route+'/results',350000,deadline,auth)
            if response['code']!=200:
                raise ValueError('ADS result manifest unavailable')
            href=asset_href(json.loads(data))
            meta,payload=call(session,limits,budget,kind,'original job body',href,limits[kind+'_transfer_cap'],deadline)
            if meta['code']!=200 or not payload.startswith((b'GRIB',b'PK')):
                raise ValueError('Recovered CAMS body has an unsupported format')
            state.update(retain(payload,private()/f'cams_{kind}.grib',meta),state='DOWNLOADED')
            break
        if outcome in TERMINAL or meta['code'] in (401,403,404,429):
            state['state']='TERMINAL'
            break
        atomically(receipt,state)
        if left(limits,budget,kind)[0]>=3:
            sleep(min(limits.get('interval_between_surface_polls_seconds',34),max(0,deadline-monotonic()-52)))
    atomically(receipt,state)
    return state


def pressure_first():
    limits,pin=sealed_scope(OUT/'V89_PRESSURE_FIRST_SCOPE.json')
    original,original_pin=sealed_scope(SCOPE)
    before=load(V88/'V88_ADS_LEDGER.json')+load(OUT/'V89_ADS_LEDGER.json')
    if any(row['method']=='POST' and row['track']=='surface' for row in before):
        raise ValueError('An earlier surface submission must be reused')
    named={x['day']:x['cycle'] for x in original['initial'] if x['gas']=='NO2'}
    trimmed=dict(original,ads_cycles=[named[d] for d in limits['dates']])
    base=inputs(original,'surface')['inputs']
    base['date']=[f"{d[:10]}/{d[:10]}" for d in trimmed['ads_cycles']]
    profile_job=verify_job(load(private88()/'ads_profile.json'),original_pin,'job')
    scope_record=load(V88/'V88_ADS_PROFILE_RECEIPT.json')
    budget=Budget(private()/'pressure_first.sqlite3',limits,pin)
    history=budget.records()
    elapsed=(datetime.now(UTC)-datetime.fromisoformat(history[0]['start'])).total_seconds() if history else 0
    deadline=monotonic()+max(0,limits['max_wall_seconds']-elapsed)
    statuses={}
    session,auth=ads_session()
    try:
        with session:
            handle=private()/'ads_surface_first.json'
            if handle.exists():
                surface_job=verify_job(load(handle),pin,'job')
            else:
                if any(r['method']=='POST' for r in budget.records()):
                    raise ValueError('Reserved ADS submission has no recoverable handle')
                route=API+f'/retrieve/v1/processes/{DATASET}/execution'
                meta,reply=call(session,limits,budget,'surface','first pressure-first surface submission',route,320000,deadline,
                                 auth,{'inputs':base})
                payload=json.loads(reply)
                surface_job=payload.get('jobID') or payload.get('job_id') or payload.get('id')
                if meta['code']!=201 or not isinstance(surface_job,str) or not re.fullmatch('[A-Za-z0-9-]{12,80}',surface_job):
                    statuses['surface']=f'SUBMISSION_NOT_ACCEPTED_HTTP_{meta["code"]}'
                    return statuses
                atomically(handle,dict(job=surface_job,scope_sha256=pin))
            p=OUT/'V89_ADS_FINAL_PROFILE_RECEIPT.json'
            if not p.exists() and not any(r['track']=='profile' for r in budget.records()):
                res=resolve(session,auth,budget,limits,scope_record,'profile',deadline,profile_job,p.name)
                statuses['profile']=res['state']
            p=OUT/'V89_ADS_SURFACE_RECEIPT.json'
            if p.exists() and load(p)['state']=='DOWNLOADED':
                checked_asset(private(),load(p))
                statuses['surface']='DOWNLOADED'
            else:
                statuses['surface']=resolve(session,auth,budget,limits,scope_record,'surface',deadline,surface_job)['state']
    except (ValueError,OSError,KeyError) as exc:
        statuses.update(failure=type(exc).__name__)
    finally:
        atomically(OUT/'V89_PRESSURE_FIRST_LEDGER.json',budget.records())
        atomically(OUT/'V89_PRESSURE_FIRST_STATUS.json',statuses)
    return statuses


def run():
    limits,pin=sealed_scope(OUT/'V89_ADS_SCOPE.json')
    original,old_pin=sealed_scope(SCOPE)
    prev=load(V88/'V88_ADS_PROFILE_RECEIPT.json')
    if prev['scope_sha256']!=old_pin or any(x['track']=='surface' and x['method']=='POST' for x in load(V88/'V88_ADS_LEDGER.json')):
        raise ValueError('The predecessor receipt or absence of a surface submission cannot be verified')
    saved=load(private88()/'ads_profile.json')
    orig_id=verify_job(saved,old_pin,'job')
    budget=Budget(private()/'ads.sqlite3',limits,pin)
    history=budget.records()
    elapsed=(datetime.now(UTC)-datetime.fromisoformat(history[0]['start'])).total_seconds() if history else 0
    deadline=monotonic()+max(0,limits['max_wall_seconds']-elapsed)
    state={}
    session,auth=ads_session()
    try:
        with session:
            out=OUT/'V89_ADS_PROFILE_RECEIPT.json'
            recovered=load(out) if out.exists() else {}
            if recovered.get('state')=='DOWNLOADED':
                checked_asset(private(),recovered)
            else:
                recovered=resolve(session,auth,budget,limits,prev,'profile',deadline,orig_id)
            state['profile']=recovered['state']
            if state['profile']!='DOWNLOADED':
                return state
            out=OUT/'V89_ADS_SURFACE_RECEIPT.json'
            prior=load(out) if out.exists() else {}
            if prior.get('state')=='DOWNLOADED':
                checked_asset(private(),prior)
                state['surface']='DOWNLOADED'
                return state
            path=private()/'ads_surface_first.json'
            if not path.exists():
                if any(r['track']=='surface' and r['method']=='POST' for r in budget.records()):
                    raise ValueError('A reserved surface POST lacks a verified handle')
                dest=API+f'/retrieve/v1/processes/{DATASET}/execution'
                meta,data=call(session,limits,budget,'surface','first surface submission',dest,320000,deadline,auth,inputs(original,'surface'))
                payload=json.loads(data)
                key=payload.get('jobID') or payload.get('job_id') or payload.get('id')
                if meta['code']!=201 or not isinstance(key,str) or not re.fullmatch('[A-Za-z0-9-]{12,80}',key):
                    state['surface']=f'SUBMISSION_NOT_ACCEPTED_HTTP_{meta["code"]}'
                    return state
                atomically(path,dict(job=key,scope_sha256=pin))
            surface_id=verify_job(load(path),pin,'job')
            state['surface']=resolve(session,auth,budget,limits,prev,'surface',deadline,surface_id)['state']
            return state
    except (ValueError,OSError,KeyError) as exc:
        state.update(failure=type(exc).__name__,bounded=True)
        return state
    finally:
        atomically(OUT/'V89_ADS_LEDGER.json',budget.records())
        atomically(OUT/'V89_ADS_STATUS.json',state)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pressure-first',action='store_true')
    print(pressure_first() if parser.parse_args().pressure_first else run())
