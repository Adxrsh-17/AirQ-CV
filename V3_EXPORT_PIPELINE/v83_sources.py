"""Perform the V8.3 public information and Chennai catalogue feasibility gates."""

import argparse
from collections import Counter
import json
from datetime import UTC, date, datetime, timedelta
from time import monotonic
from urllib.parse import urlsplit

import numpy as np
import requests

from .v3f_cams import advertised
from .v6_observation_evidence import PM
from .v6_uk_benchmark import read_defra_pm25
from .v76_ads import API, atomically, sealed_scope
from .v76_qualification import checked_asset
from .v78_roster import write_csv
from .v80_acquire import Budget, retain, send
from .v83_acquire import OUT, private, remaining


def fetch(session, scope, budget, track, key, url, cap):
    receipt=OUT/f'V83_{key.upper()}_RECEIPT.json'
    if receipt.exists():
        saved=json.loads(receipt.read_bytes())
        if saved['scope_sha256']!=budget.pin or saved['source']!=url:
            raise ValueError('Source receipt does not match scope')
        return saved,checked_asset(private(),saved).read_bytes() if 'file' in saved else b''
    if any(r['purpose']==key for r in budget.records()):
        raise ValueError('A prior attempt needs recovery before a retry')
    old=budget.records()
    if old and (datetime.now(UTC)-datetime.fromisoformat(old[0]['start'])).total_seconds()+52>=scope['max_wall_seconds']:
        raise ValueError('Insufficient wall-time allowance for another request')
    count, size=remaining(scope,budget)
    if not count or size<2:
        raise ValueError('Stage budget spent')
    host=urlsplit(url).hostname
    approved={'data.elexon.co.uk','uk-air.defra.gov.uk','meta.icos-cp.eu',
              'ads.atmosphere.copernicus.eu','object-store.os-api.cci2.ecmwf.int'}
    if host not in approved:
        raise ValueError('Unexpected source host')
    try:
        meta,body=send(session,budget,track,'GET',url,key,min(cap,size-1))
    except (requests.RequestException,ValueError):
        last=budget.records()[-1]
        meta=dict(code=last['status'],bytes=last['bytes'],error=last['error'])
        body=b''
    if body:
        meta=retain(body,private()/f'{track}-{key}.payload',meta)
    saved=dict(**meta,source=url,scope_sha256=budget.pin)
    atomically(receipt,saved)
    return saved,body


def season_onsets(body, site, name, protocol):
    year=protocol['year']
    start=datetime(year,1,1,tzinfo=UTC)
    all_hours={start+timedelta(hours=i) for i in range((datetime(year+1,1,1,tzinfo=UTC)-start).days*24)}
    (rows,states,_),tags,clock=read_defra_pm25(body,dict(id=site,name=name),all_hours)
    good={stamp:r[PM] for stamp,r in rows.items() if PM in r}
    train=[x for t,x in good.items() if t.month in protocol['fit_months']]
    if len(train)<24*30:
        raise ValueError('Training observations insufficient to define PM2.5 threshold')
    threshold=float(np.quantile(train,.90))
    outcomes=[]
    H=timedelta(hours=1)
    for fold,months in protocol['folds'].items():
        stats=Counter()
        events=[]
        for day in (start+timedelta(days=i) for i in range(len(all_hours)//24)):
            if day.month not in months:
                continue
            stats['scheduled']+=1
            hist=[good.get(day+n*H) for n in protocol['history_hours']]
            actual=[good.get(day+n*H) for n in protocol['verification_hours']]
            if None in hist:
                continue
            stats['history_complete']+=1
            if None in actual:
                continue
            stats['verified']+=1
            former=hist[-1]
            if former>=threshold:
                stats['known_elevated']+=1
                continue
            stats['asof_risk']+=1
            hidden=any(x>=threshold for x in actual[:3])
            future=any(x>=threshold for x in actual[3:])
            alarm=hist[-1]>hist[0]
            stats['alarms']+=alarm
            if hidden:
                stats['occult_elevated']+=1
                stats['alarms_occult']+=alarm
            onset=bool(future and not hidden)
            stats['onsets']+=onset
            if onset:
                events.append(day.date().isoformat())
                stats['alarms_onset']+=alarm
            else:
                stats['false_for_new_onset']+=alarm
        previous=None
        episode_starts=[]
        for day in map(date.fromisoformat,events):
            if previous is None or (day-previous).days>1:
                episode_starts.append(day.isoformat())
            previous=day
        outcomes.append(dict(site=site,fold=fold,threshold_ug_m3=threshold,fit_hours=len(train),
                             clock=clock,unit_alias_rows=tags,ratified_hours=len(good),
                             non_ratified_status=json.dumps({k:v for k,v in states[PM].items() if k!='R'}),
                             **{k:stats[k] for k in ('scheduled','history_complete','verified','known_elevated',
                                'asof_risk','alarms','occult_elevated','alarms_occult','onsets','alarms_onset','false_for_new_onset')},
                             distinct_episode_starts=len(episode_starts),episode_dates=';'.join(episode_starts),
                             retrospective=True))
    return outcomes


def operations(body, expected):
    value=json.loads(body)
    records=value if isinstance(value,list) else value.get('data',[])
    assigned=[r for r in records if expected in (r.get('bmUnit'),r.get('bmUnitId'))]
    tokens=('startTime','settlementDate','settlementPeriod','publishTime','documentRevisionNumber','quantity',
            'levelFrom','levelTo','generation')
    fields={k:sum(k in r and r[k] is not None for r in assigned) for k in tokens}
    times=[r['publishTime'] for r in assigned if r.get('publishTime')]
    return dict(returned_rows=len(records),verified_unit_rows=len(assigned),fields=fields,
                first_provider_publish=min(times,default=None),last_provider_publish=max(times,default=None),
                pollutant_emission_mass_observed=False)


def sources(session, scope, budget):
    summary={}
    episode_rows=[]
    units={'drax':'T_DRAXX-1','ratcliffe':'T_RATCU-1'}
    for key,(url,cap) in scope['acquisitions'].items():
        meta,body=fetch(session,scope,budget,'sources',key,url,cap)
        summary[key]={k:meta.get(k) for k in ('code','bytes','sha256','error')}
        if meta['code']!=200:
            continue
        try:
            if key.split('_')[0] in units:
                summary[key].update(operations(body,units[key.split('_')[0]]))
            elif key in scope['episodes']['stations']:
                episode_rows.extend(season_onsets(body,key,scope['episodes']['stations'][key],scope['episodes']))
            elif key=='trainou':
                text=body.decode('utf-8')
                summary[key].update(station_identity='Trainou' in text,co_release='ICOS ATC CO Release' in text,
                                    station_height_verified='50.0 m' in text,data_values_downloaded=False)
        except (ValueError,KeyError,IndexError,StopIteration) as exc:
            summary[key]['validation_failure']=str(exc)[:180]
    if episode_rows:
        write_csv(OUT/'V83_ONSET_SUPPORT.csv',episode_rows)
    return dict(sources=summary,onset_station_folds=len(episode_rows),qualified_industry_clusters=0,
                qualified_background_regions=0,matched_fixed_blend_available=False,model_fits=0)


def intersects_day(row, day):
    return any(a<=day<=(b or a) for span in row.get('date',[]) for a,_,b in (span.partition('/'),))


def chennai(session, scope, budget):
    root=API+'/catalogue/v1/collections/'+scope['dataset']
    meta,body=fetch(session,scope,budget,'metadata','cams_catalogue',root,400000)
    if meta['code']!=200:
        return dict(state='CATALOGUE_UNAVAILABLE',http=meta['code'])
    collection=json.loads(body)
    if collection['id']!=scope['dataset']:
        raise ValueError('Unexpected ADS source id')
    links={r['rel']:r['href'] for r in collection['links']}
    items={}
    for role in ('constraints','form','retrieve'):
        meta,body=fetch(session,scope,budget,'metadata','cams_'+role,links[role],850000)
        if meta['code']!=200:
            return dict(state='REQUIRED_METADATA_UNAVAILABLE',role=role,http=meta['code'])
        items[role]=json.loads(body)
    constraints=items['constraints']
    if len(constraints)==1 and isinstance(constraints[0],list):
        constraints=constraints[0]
    if not constraints or any(not isinstance(r,dict) for r in constraints):
        raise ValueError('Unexpected ADS constraints shape')
    levels={str(i) for i in range(1,1+scope['model_level_count'])}
    comparison=[]
    for text in scope['nominal_issues']:
        issue=datetime.fromisoformat(text)
        for age in (12,24):
            cycle=issue-timedelta(hours=age)
            day=cycle.date(); clock=cycle.strftime('%H:%M')
            expected=set(range(age,age+97,3))
            for variable in (*scope['variables'],scope['pressure_variable']):
                eligible=[r for r in constraints if intersects_day(r,day.isoformat()) and
                          variable in r.get('variable',[]) and clock in r.get('time',[]) and
                          scope['forecast_type'] in r.get('type',[])]
                leads=set(advertised(eligible,day,clock,variable,scope['forecast_type']))
                available={str(x) for r in eligible for x in r.get('model_level',[])}
                full=[r for r in eligible if levels<=set(map(str,r.get('model_level',[])))]
                full_leads=set(advertised(full,day,clock,variable,scope['forecast_type']))
                comparison.append(dict(issue=text,cycle=cycle.isoformat(),variable=variable,
                     offered_levels=len(available),maximum_step=max(leads,default=None),
                     missing_three_hour_leads=sorted(expected-leads),
                     three_hour_target_window_advertised=expected<=leads,
                     full_profile_and_leads=expected<=full_leads if variable in scope['variables'] else None,
                     actual_availability_verified=False))
    return dict(state='METADATA_CHECKED_NO_VINTAGE_OR_PAYLOAD',comparison=comparison,
                surface_pressure_advertised=any(scope['pressure_variable'] in r.get('variable',[]) for r in constraints),
                form_field_names=[r.get('name') for r in items['form'] if isinstance(r,dict)]
                    if isinstance(items['form'],list) else sorted(items['form']),
                original_inputs_acquired=False,retrieval_sensitivity_acquired=False,protected_target_access=False)


def partial_column(mass_ratio, pressure_edges_pa, molar_mass_kg_per_mol):
    """Convert complete top-to-bottom model layer mass ratios to mol/m²."""
    ratios=np.asarray(mass_ratio,dtype=float)
    thickness=np.diff(np.asarray(pressure_edges_pa,dtype=float))
    if (ratios.ndim!=1 or len(ratios)==0 or thickness.shape!=ratios.shape or
            not np.all(np.isfinite(ratios)) or not np.all(np.isfinite(thickness)) or
            not np.all(thickness>0) or not np.isfinite(molar_mass_kg_per_mol) or molar_mass_kg_per_mol<=0):
        raise ValueError('Complete finite pressure interfaces and layer mass ratios required')
    return ratios*thickness/(9.80665*molar_mass_kg_per_mol)


def run(track):
    key='CHENNAI' if track=='metadata' else 'INFORMATION'
    scope,pin=sealed_scope(OUT/f'V83_{key}_SCOPE.json')
    ledger_track='metadata' if track=='metadata' else 'sources'
    budget=Budget(private()/f'{ledger_track}-attempts.sqlite3',scope,pin)
    started=monotonic()
    with requests.Session() as session:
        session.auth=lambda request: request
        if track=='metadata':
            result=chennai(session,scope,budget)
        elif track in ('operations','operation_vintage'):
            key='OPERATION_RECOVERY' if track=='operations' else 'OPERATION_VINTAGE'
            extra,extra_pin=sealed_scope(OUT/f'V83_{key}.json')
            result=sources(session,{**scope,'acquisitions':extra['acquisitions']},budget)
            result.update(recovery_sha256=extra_pin)
        else:
            result=sources(session,scope,budget)
    attempts=budget.records()
    envelope=(datetime.fromisoformat(attempts[-1]['end'])-
              datetime.fromisoformat(attempts[0]['start'])).total_seconds()
    proof=dict(scope_sha256=pin,requests=len(attempts),response_bytes=sum(r['bytes'] or 0 for r in attempts),
               seconds=monotonic()-started,request_envelope_seconds=envelope,openaq_requests=0,**result)
    if proof['requests']>scope['total_attempt_limit'] or proof['response_bytes']>scope['max_received_bytes']:
        raise ValueError('Stage scope exceeded')
    atomically(OUT/f'V83_{key}_LEDGER.json',attempts)
    atomically(OUT/f'V83_{key}_VERIFICATION.json',proof)
    return proof


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('track',choices=('metadata','sources','operations','operation_vintage'))
    print(json.dumps(run(parser.parse_args().track)))
