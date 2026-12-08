"""Acquire the four preregistered NO2 station files under one resumable budget."""

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import re
from time import monotonic, sleep

import requests

from .contract import ROOT
from .v76_ads import API, ads_session, asset_href, atomically, sealed_scope
from .v76_qualification import checked_asset
from .v80_acquire import Budget, retain, send

OUT=ROOT/'experiments/AIRQ_ASTRA_V8_3_PHASE_AND_SOURCES_20261206'
PHASE_SCOPE=OUT/'V83_PHASE_ACQUISITION.json'


def private():
    p=Path(os.environ['LOCALAPPDATA'])/'AirQAstra/V8-3-Private'
    if not p.is_dir() or p.resolve()!=p or 'onedrive' in str(p).casefold():
        raise ValueError('Verified unsynced analysis cache required')
    return p


def request(months):
    return {'inputs':dict(variable=['nitrogen_dioxide'],country=['france'],type=['raw','mos_optimised'],
                          leadtime_hour=['0-23'],year=['2024'],month=months,
                          day=[f'{n:02}' for n in range(1,32)],include_station_metadata='yes')}


def remaining(scope,budget):
    ledger=budget.records()
    # Count a failed or interrupted reservation as spent. Store response bytes before any use.
    if any(row['end'] is None for row in ledger):
        raise ValueError('An unresolved network send is recorded in the ledger')
    return scope['total_attempt_limit']-len(ledger),scope['max_received_bytes']-sum(row['bytes'] or 0 for row in ledger)


def exchange(session,scope,budget,endpoint,purpose,token=None,inputs=None,cap=500000):
    attempts,body_bytes=remaining(scope,budget)
    if attempts<=0 or body_bytes<2:
        raise ValueError('Acquisition budget spent')
    return send(session,budget,'point','GET' if inputs is None else 'POST',endpoint,purpose,
                min(cap,body_bytes-1),token,inputs)


def submit_phase(session,token,scope,budget,phase,unsubmitted_after,deadline):
    note_file=OUT/f'V83_NO2_{phase}_RECEIPT.json'
    stem=f'no2_2024_{phase}'; asset=private()/f'{stem}.zip'; handle=private()/f'{stem}.job.json'
    if note_file.exists():
        entry=json.loads(note_file.read_bytes())
        if entry['scope_sha256']!=budget.pin:
            raise ValueError('NO2 receipt outside sealed scope')
        if entry['state']=='DOWNLOADED':
            checked_asset(private(),entry)
            return entry
        if entry['state']=='TERMINAL':
            return entry
    slots,_=remaining(scope,budget)
    reserve=4*unsubmitted_after
    if not handle.exists():
        if slots<4+reserve or monotonic()+7>=deadline:
            return dict(state='DEFERRED_BUDGET')
        meta,body=exchange(session,scope,budget,API+f'/retrieve/v1/processes/{scope["dataset"]}/execution',
                           f'{phase} submit',token,request(scope['months'][phase]))
        response=json.loads(body)
        key=response.get('jobID') or response.get('job_id') or response.get('id')
        if meta['code']!=201 or not isinstance(key,str) or not re.fullmatch(r'[A-Za-z0-9-]{12,80}',key):
            terminal=dict(state='TERMINAL',http=meta['code'],scope_sha256=budget.pin)
            atomically(note_file,terminal)
            return terminal
        atomically(handle,dict(key=key,scope_sha256=budget.pin,submitted_utc=meta['received_utc']))
        # An immediate poll rarely sees terminal state, especially with cold storage.
        sleep(min(42,max(0,deadline-monotonic()-4)))
    job=json.loads(handle.read_bytes())
    if job['scope_sha256']!=budget.pin:
        raise ValueError('Active ADS handle belongs to another scope')
    route=API+'/retrieve/v1/jobs/'+job['key']
    while monotonic()+5<deadline:
        slots,_=remaining(scope,budget)
        if slots<3+reserve:
            break
        meta,body=exchange(session,scope,budget,route,f'{phase} status',token)
        provider=json.loads(body).get('status'); result=dict(state='PENDING',scope_sha256=budget.pin,
               submitted_utc=job['submitted_utc'],checked_utc=meta['received_utc'],status_code=meta['code'],provider_state=provider)
        if provider in ('successful','completed','succeeded'):
            check,raw=exchange(session,scope,budget,route+'/results',f'{phase} result',token)
            if check['code']!=200:
                raise ValueError('ADS result metadata unavailable')
            item,body=exchange(session,scope,budget,asset_href(json.loads(raw)),f'{phase} download',cap=3800000)
            if item['code']!=200 or not body.startswith(b'PK'):
                raise ValueError('ADS result is not a station ZIP')
            result.update(retain(body,asset,item),state='DOWNLOADED')
            atomically(note_file,result)
            return result
        if provider in ('rejected','failed','dismissed','cancelled','canceled'):
            result.update(state='TERMINAL')
            atomically(note_file,result)
            return result
        atomically(note_file,result)
        sleep(min(35,max(0,deadline-monotonic()-4)))
    return json.loads(note_file.read_bytes()) if note_file.exists() else dict(state='PENDING',scope_sha256=budget.pin)


def run():
    scope,pin=sealed_scope(PHASE_SCOPE); budget=Budget(private()/'point_attempts.sqlite3',scope,pin)
    old=budget.records()
    receipt=OUT/'V83_PHASE_ACQUISITION_RECEIPT.json'
    if receipt.exists():
        prior=json.loads(receipt.read_bytes())
        prefix=json.loads((OUT/'V83_POINT_REQUEST_LEDGER.json').read_bytes())
        if prior['scope_sha256']!=pin or old[:len(prefix)]!=prefix:
            raise ValueError('Sealed primary acquisition ledger differs')
        if all(prior['status'].get(p)=='DOWNLOADED' for p in scope['months']):
            for phase in scope['months']:
                checked_asset(private(),json.loads((OUT/f'V83_NO2_{phase}_RECEIPT.json').read_bytes()))
            print(json.dumps(prior))
            return
        if len(old)!=len(prefix):
            raise ValueError('An acquisition supplement is already present')
    # A resumed call uses the original foreground allowance, not a new ten-minute timer.
    elapsed=(datetime.now(UTC)-datetime.fromisoformat(old[0]['start'])).total_seconds() if old else 0
    deadline=monotonic()+max(0,scope['max_wall_seconds']-elapsed)
    began=monotonic(); status={}; session,token=ads_session()
    try:
        with session:
            order=list(scope['months'])
            for i,phase in enumerate(order):
                result=submit_phase(session,token,scope,budget,phase,len(order)-i-1,deadline)
                status[phase]=result['state']
                if result['state']!='DOWNLOADED':
                    break
    except (OSError,ValueError,KeyError,requests.RequestException) as exc:
        status['execution_error']=type(exc).__name__
    finally:
        ledger=budget.records(); atomically(OUT/'V83_POINT_REQUEST_LEDGER.json',ledger)
        proof=dict(scope_sha256=pin,status=status,requests=len(ledger),bytes=sum(r['bytes'] or 0 for r in ledger),
                   elapsed_seconds=monotonic()-began,one_active_provider_job=True,openaq_requests=0)
        atomically(receipt,proof)
        print(json.dumps(proof))


def recover():
    scope,pin=sealed_scope(PHASE_SCOPE)
    extra,_=sealed_scope(OUT/'V83_PHASE_RECOVERY.json')
    prefix=json.loads((OUT/'V83_POINT_REQUEST_LEDGER.json').read_bytes())
    prior=json.loads((OUT/'V83_PHASE_VERIFICATION.json').read_bytes())
    if prior['state']!='BLOCKED_MATCHED_SUPPORT' or prior['acquisition_sha256']!=pin:
        raise ValueError('The registered primary support failure must exist')
    budget=Budget(private()/'point_attempts.sqlite3',scope,pin)
    rows=budget.records()
    if rows[:len(prefix)]!=prefix or any(not r['purpose'].startswith('recovery ') for r in rows[len(prefix):]):
        raise ValueError('Recovery would replace the prior ledger or use an unrelated request')
    deadline=monotonic()+max(0,scope['max_wall_seconds']-
                              (datetime.now(UTC)-datetime.fromisoformat(rows[0]['start'])).total_seconds())
    scope={**scope,'months':{**scope['months'],'recovery':extra['months']}}
    session,token=ads_session()
    with session:
        result=submit_phase(session,token,scope,budget,'recovery',0,deadline)
    output=OUT/'V83_POINT_RECOVERY_LEDGER.json'
    if not output.exists() or json.loads(output.read_bytes())!=budget.records():
        atomically(output,budget.records())
    print(result['state'])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--recover',action='store_true')
    recover() if cli.parse_args().recover else run()
