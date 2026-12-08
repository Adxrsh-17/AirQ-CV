"""Screen an alternative ratified PM2.5 network without fitting or recalibrating V7.9."""

from datetime import UTC,datetime,timedelta
import json

import requests

from .v6_observation_evidence import PM
from .v6_uk_benchmark import read_defra_pm25
from .v76_ads import atomically,sealed_scope
from .v76_qualification import checked_asset
from .v80_acquire import Budget,retain,send
from .v81_acquire import OUT,private


def run():
    scope,pin=sealed_scope(OUT/'V81_PM25_ALTERNATIVE_SCOPE.json')
    ledger=Budget(private()/'pm_screen.sqlite3',scope,pin)
    begin,end=(datetime(2026,m,1,tzinfo=UTC) for m in (1,10))
    day=timedelta(days=1); hour=timedelta(hours=1)
    dates=[begin+i*day for i in range((end-begin).days)]
    expected={begin+i*hour for i in range(1,8761)}
    all_hours={}
    summary={}
    for site,name in scope['sites'].items():
        note=OUT/f'V81_AURN_{site}_RECEIPT.json'
        if not note.exists():
            filename=f'{site}_2026.csv'
            with requests.Session() as session:
                proof,body=send(session,ledger,'pm_monitor','GET',scope['host']+filename+'?v=1',
                                f'2026 verified-hour source {site}',scope['per_asset_bytes'])
            payload=dict(proof,scope_sha256=pin,site=site,state='UNAVAILABLE')
            if proof['code']==200 and body:
                payload.update(retain(body,private()/filename,proof),state='DOWNLOADED')
            atomically(note,payload)
        receipt=json.loads(note.read_bytes())
        summary[site]=dict(http=receipt['code'],bytes=receipt['bytes'],ratified_hours=0)
        if receipt['state']!='DOWNLOADED':
            continue
        path=checked_asset(private(),receipt)
        try:
            (obs,_,_),_,clock=read_defra_pm25(path.read_bytes(),dict(id=site,name=name),expected)
        except (ValueError,KeyError) as exc:
            summary[site]['qualification']='SOURCE_VALIDATION_FAILED'
            summary[site]['exception']=type(exc).__name__
            continue
        all_hours[site]={t:v[PM] for t,v in obs.items() if t<end and PM in v}
        summary[site].update(qualification='RATIFIED_HOURLY',ratified_hours=len(all_hours[site]),clock=clock)
    counts={}
    anchors=scope['support_hours_before_origin_day']+[scope['daily_anchor_utc_hour']]
    for label,months in [('winter',[1,2,3]),('spring',[4,5,6]),('summer',[7,8,9])]:
        eligible=[]; episodes=0; was_high=False
        for t in (j for j in dates if j.month in months):
            if len(all_hours)<2 or any(not all(t+h*hour in obs for h in anchors) for obs in all_hours.values()):
                continue
            high=any(obs[t+15*hour]>=scope['absolute_screening_threshold_ug_m3'] for obs in all_hours.values())
            episodes+=high and not was_high
            was_high=high
            eligible.append(high)
        counts[label]=dict(matched_monitor_dates=len(eligible),high_dates=sum(eligible),minimum_separate_episodes=episodes)
    result=dict(scope_sha256=pin,stations=summary,development_counts=counts,
                eligible_for_promotion=False,matched_raw_mos=False,request_ledger=ledger.records(),models_fitted=0)
    atomically(OUT/'V81_PM25_ALTERNATIVE_FEASIBILITY.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='request_ledger'}))


if __name__=='__main__':
    run()
