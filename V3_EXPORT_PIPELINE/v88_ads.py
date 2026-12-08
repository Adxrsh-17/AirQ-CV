"""Issue and resume the two bounded multi-origin CAMS forecast extractions."""

from datetime import datetime
import json
import re
from time import monotonic,sleep

from .v76_ads import API,ads_session,asset_href,atomically,sealed_scope
from .v76_qualification import checked_asset
from .v80_acquire import Budget,retain
from .v84_acquire import READY,TERMINAL,call,left
from .v86_acquire import load
from .v88_scope import OUT,SCOPE,private

DATASET='cams-global-atmospheric-composition-forecasts'
VARIABLES={'profile':['nitrogen_dioxide','carbon_monoxide','sulphur_dioxide'],
           'surface':['surface_pressure','total_column_nitrogen_dioxide','total_column_carbon_monoxide','total_column_sulphur_dioxide']}


def inputs(scope,kind):
    cycles=[datetime.fromisoformat(x) for x in scope['ads_cycles']]
    if any((x.hour,x.minute,x.year)!=(12,0,2023) for x in cycles) or len(set(cycles))!=6:
        raise ValueError('Cross-cycle ADS request differs from the six predeclared 2023 origins')
    dates=[f'{d.date()}/{d.date()}' for d in cycles]
    data=dict(date=dates,time=['12:00'],type=['forecast'],leadtime_hour=list(map(str,scope['steps'])),
              area=scope['area'],data_format='grib',variable=VARIABLES[kind])
    if kind=='profile':
        data['model_level']=list(map(str,range(1,138)))
    return {'inputs':data}


def retrieval(session,auth,budget,limits,scope,kind,deadline):
    store=private()
    p=OUT/f'V88_ADS_{kind.upper()}_RECEIPT.json'
    job=store/f'ads_{kind}.json'
    if p.exists():
        old=load(p)
        if old['scope_sha256']!=budget.pin:
            raise ValueError('Previous ADS receipt is outside the sealed scope')
        if old['state']=='DOWNLOADED':
            checked_asset(store,old)
            return old
        if old['state'] in ('REJECTED','TERMINAL'):
            return old
    if not job.exists():
        action=API+f'/retrieve/v1/processes/{DATASET}/execution'
        meta,body=call(session,limits,budget,kind,'submission',action,350000,deadline,auth,inputs(scope,kind))
        reply=json.loads(body)
        ident=reply.get('jobID') or reply.get('job_id') or reply.get('id')
        if meta['code']!=201 or not isinstance(ident,str) or not re.fullmatch('[A-Za-z0-9-]{12,80}',ident):
            result=dict(state='REJECTED',http=meta['code'],scope_sha256=budget.pin)
            retain(body,store/f'ads_{kind}_submission.payload',meta)
            atomically(p,result)
            return result
        atomically(job,dict(job=ident,scope_sha256=budget.pin,submitted_utc=meta['received_utc']))
    saved=load(job)
    if saved['scope_sha256']!=budget.pin:
        raise ValueError('Private saved ADS job scope changed')
    route=API+'/retrieve/v1/jobs/'+saved['job']
    state=dict(state='PENDING',scope_sha256=budget.pin,submitted_utc=saved['submitted_utc'])
    while left(limits,budget,kind)[0]>=3 and monotonic()+52<deadline:
        meta,body=call(session,limits,budget,kind,'existing status',route,350000,deadline,auth)
        current=json.loads(body).get('status')
        state.update(provider_state=current,http=meta['code'],checked_utc=meta['received_utc'])
        if current in READY:
            answer,body=call(session,limits,budget,kind,'result manifest',route+'/results',350000,deadline,auth)
            if answer['code']!=200:
                raise ValueError('Result metadata unavailable')
            loc=asset_href(json.loads(body))
            receipt,data=call(session,limits,budget,kind,'download exact job',loc,18500000,deadline)
            if receipt['code']!=200 or not data.startswith((b'GRIB',b'PK')):
                raise ValueError('Unexpected or incomplete forecast body')
            state.update(retain(data,store/f'cams_{kind}.grib',receipt),state='DOWNLOADED')
            break
        if current in TERMINAL or meta['code'] in (401,403,404,429):
            state['state']='TERMINAL'
            break
        atomically(p,state)
        sleep(min(45,max(0,deadline-monotonic()-52)))
    atomically(p,state)
    return state


def run(resume=False):
    scope,pin=sealed_scope(SCOPE)
    resource=scope['resource_limits']
    maximum=resource['ads_max_total_requests']
    surface_slots=9 if resume and (private()/'ads_profile.json').exists() and not (private()/'ads_surface.json').exists() else maximum//2
    limits=dict(request_limit_by_track={'profile':maximum-surface_slots,'surface':surface_slots},
                total_attempt_limit=maximum,max_received_bytes=resource['ads_max_transfer_bytes'])
    budget=Budget(private()/'ads.sqlite3',limits,pin)
    from datetime import UTC
    start=budget.records()
    used=(datetime.now(UTC)-datetime.fromisoformat(start[0]['start'])).total_seconds() if start else 0
    deadline=monotonic()+max(0,resource['ads_max_wall_seconds']-used)
    statuses={}
    try:
        session,auth=ads_session()
        with session:
            for kind in VARIABLES:
                result=retrieval(session,auth,budget,limits,scope,kind,deadline)
                statuses[kind]=result['state']
                if result['state']!='DOWNLOADED':
                    break
    except (OSError,ValueError,KeyError) as exc:
        statuses.update(error=type(exc).__name__,reason=str(exc)[:150] if isinstance(exc,ValueError) else None)
    finally:
        atomically(OUT/'V88_ADS_LEDGER.json',budget.records())
        atomically(OUT/'V88_ADS_STATUS.json',statuses)
    return statuses


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('--resume',action='store_true')
    print(run(cli.parse_args().resume))
