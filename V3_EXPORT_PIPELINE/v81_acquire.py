"""Recover compact, sealed surface gas archives and hourly issued weather."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import json
import os
from pathlib import Path
import re
from threading import Lock
from time import monotonic, sleep
from urllib.parse import urlencode

import requests

from .contract import ROOT, digest
from .v76_ads import ads_session, asset_href, atomically, sealed_scope
from .v76_qualification import checked_asset
from .v80_acquire import CODES, EEA, OUT as V80, Budget, ads_meta, cached_pm25, private as prior_private, retain, send

OUT = ROOT / 'experiments/AIRQ_ASTRA_V8_1_COMPETITIVE_GASES_20261205'
PROTOCOL = OUT / 'V81_ACQUISITION_PROTOCOL.json'
METADATA = 'https://air.discomap.eea.europa.eu/arcgis/rest/services/AirQuality/AirQualityDownloadServiceEUMonitoringStations/MapServer'
WEATHER_FIELDS = {'boundary_layer_height':'m', 'relative_humidity_2m':'%', 'precipitation':'mm',
                  'temperature_2m':'°C', 'shortwave_radiation':'W/m²', 'surface_pressure':'hPa',
                  'wind_speed_10m':'m/s', 'wind_direction_10m':'°'}


def private():
    local = Path(os.environ['LOCALAPPDATA']) / 'AirQAstra/V8-1-Private'
    if not local.is_dir() or local.resolve() != local or 'onedrive' in str(local).lower():
        raise ValueError('V8.1 private cache is unavailable')
    return local


def state():
    plan, pin = sealed_scope(PROTOCOL)
    return plan, Budget(private() / 'attempts.sqlite3', plan, pin)


def schedule(plan):
    excluded = set(plan['exclude_as_origin'])
    output = {}
    for phase, bounds in plan['periods'].items():
        start, end = map(date.fromisoformat, bounds)
        output[phase] = [(start + timedelta(days=d)).isoformat() for d in range((end - start).days)
                         if (start + timedelta(days=d)).isoformat() not in excluded]
    return output


def jobs(plan):
    point = {}
    for name, (year, months) in plan['point_batches'].items():
        req = dict(variable=plan['point_variables'], country=['france'], type=['raw','mos_optimised'],
                   leadtime_hour=['0-23','24-47'], year=[year], month=months,
                   day=[f'{d:02}' for d in range(1,32)], include_station_metadata='yes')
        point[name] = (plan['point_dataset'], req, plan['point_body_cap_bytes'], f'{name}.zip')
    req = dict(date=['/'.join(b) for b in plan['periods'].values()],time=['00:00'],type=['forecast'],
               leadtime_hour=['15'],variable=plan['region_variables'],model=['ensemble'],level=['0'],
               area=plan['region_bounds_nwse'],data_format='grib')
    return {**point,'regional':(plan['region_dataset'],req,plan['region_body_cap_bytes'],'regional.grib')}


def inspect_cached(path, budget):
    if not path.exists():
        return None
    note = json.loads(path.read_bytes())
    if note['scope_sha256'] != budget.pin:
        raise ValueError('Cache scope hash differs')
    if note.get('state') == 'DOWNLOADED':
        checked_asset(private(), note)
    return note


def ads_final(name):
    recovery=OUT/f'V81_{name.upper()}_RECOVERY.json'
    return recovery if recovery.exists() else OUT/f'V81_{name.upper()}.json'


def run_ads(name, plan, budget, wait, recovery=False):
    host, inputs, cap, filename = jobs(plan)[name]
    suffix='_RECOVERY' if recovery else ''
    final = OUT / f'V81_{name.upper()}{suffix}.json'
    if note := inspect_cached(final, budget):
        return note
    if recovery:
        original=inspect_cached(OUT/f'V81_{name.upper()}.json',budget)
        authority,_=sealed_scope(OUT/'V81_QUEUE_RECOVERY_PROTOCOL.json')
        if (not original or original['state']!='TERMINAL' or authority['scope_sha256']!=budget.pin
                or name not in authority['retry_unchanged_after_capacity_clear']
                or digest(OUT/'V81_PROVIDER_TERMINAL_EVIDENCE.json')!=authority['terminal_evidence_sha256']):
            raise ValueError('Unchanged retry has no verified terminal queue rejection')
    track = 'regional' if name == 'regional' else 'point'
    session, token = ads_session()
    handle = private() / f'{name}{suffix}.job.json'
    with session:
        if handle.exists():
            job = json.loads(handle.read_bytes())
        else:
            code, payload = ads_meta(session,token,budget,track,'POST',f'/retrieve/v1/processes/{host}/execution',
                                     f'{name}{suffix} submit',plan,{'inputs':inputs})
            key = payload.get('jobID') or payload.get('job_id') or payload.get('id')
            if code['code'] != 201 or not isinstance(key,str) or not re.fullmatch(r'[A-Za-z0-9-]{12,80}',key):
                proof = dict(state='NOT_ACCEPTED',code=code['code'],scope_sha256=budget.pin)
                atomically(final, proof)
                return proof
            job = dict(key=key, submitted_utc=code['received_utc'], scope_sha256=budget.pin)
            atomically(handle, job)
        if job['scope_sha256'] != budget.pin:
            raise ValueError('Saved ADS job has wrong scope')
        route = '/retrieve/v1/jobs/' + job['key']
        end = monotonic() + wait
        while True:
            reply,payload = ads_meta(session,token,budget,track,'GET',route,f'{name} poll saved job',plan)
            provider = payload.get('status')
            note = dict(scope_sha256=budget.pin, submitted_utc=job['submitted_utc'], provider_state=provider,
                        checked_utc=reply['received_utc'], http_status=reply['code'],state='PENDING')
            if provider in ('successful','completed','succeeded'):
                check,data = ads_meta(session,token,budget,track,'GET',route+'/results',f'{name} result',plan)
                if check['code'] != 200:
                    raise ValueError('ADS result metadata unavailable')
                meta,body = send(session,budget,track,'GET',asset_href(data),f'{name} archive',cap)
                if meta['code'] != 200 or not body:
                    raise ValueError('ADS transfer failed')
                note.update(retain(body,private()/filename,meta),state='DOWNLOADED')
                atomically(final,note)
                return note
            if provider in ('failed','rejected','canceled','cancelled','dismissed'):
                reply,details = ads_meta(session,token,budget,track,'GET',route+'/receipt',f'{name} terminal reason',plan)
                note.update(state='TERMINAL',reason='NO_DATA' if 'no data' in json.dumps(details).lower() else 'PROVIDER_REJECTION')
                atomically(final,note)
                return note
            atomically(OUT / f'V81_{name.upper()}{suffix}_CHECKPOINT.json',note)
            remaining = end - monotonic()
            if remaining <= 0 or reply['code'] != 200:
                return note
            sleep(min(35,remaining))


def station_coords(plan):
    return {site: coords for group in plan['station_groups'].values() for site,coords in group.items()}


def gas_roster(plan):
    metadata = OUT/'V81_GAS_METADATA_ROSTER.json'
    return {**plan['gas_station_candidates'], **(json.loads(metadata.read_bytes())['selected'] if metadata.exists() else {})}


def eea_path(site, species, budget):
    if species == 'PM25':
        try:
            return cached_pm25(site)
        except (FileNotFoundError,KeyError):
            pass
    old = V80 / f'V80_EEA_{site}_{species}.json'
    if old.exists():
        proof = json.loads(old.read_bytes())
        return checked_asset(prior_private(),proof) if proof['state']=='DOWNLOADED' else None
    found = inspect_cached(OUT / f'V81_EEA_{site}_{species}.json', budget)
    return checked_asset(private(),found) if found and found['state']=='DOWNLOADED' else None


def eea(plan,budget):
    pairs = {(s,p) for s in station_coords(plan) for p in plan['obs_species_for_points']}
    pairs |= {(s,p) for s,r in gas_roster(plan).items() for p in r['species']}
    with requests.Session() as session:
        for site,species in sorted(pairs):
            filename = f'SPO-{site}_{CODES[species]}.parquet'
            path = OUT / f'V81_EEA_{site}_{species}.json'
            if (V80 / f'V80_EEA_{site}_{species}.json').exists() or path.exists():
                continue
            meta,body = send(session,budget,'eea','GET',EEA+filename,f'{site} {species}',plan['eea_cap_bytes_per_asset'])
            note = dict(**meta,scope_sha256=budget.pin,state='UNAVAILABLE',site=site,species=species)
            if meta['code']==200 and body.startswith(b'PAR1') and body.endswith(b'PAR1') and meta['etag']:
                note.update(retain(body,private()/filename,meta),state='DOWNLOADED')
            atomically(path,note)
    return {'site_species_pairs':len(pairs)}


def arcgis(path, params, budget):
    with requests.Session() as session:
        note, body = send(session,budget,'metadata','GET',METADATA+path+'?'+urlencode(params),
                          f'EEA station metadata {path}',850000)
    return note,json.loads(body) if body.startswith(b'{') else {}


def discover_metadata(budget):
    meta,data = arcgis('',{'f':'json'},budget)
    receipt = dict(http_status=meta['code'],layers=data.get('layers',[]),
                   scope_sha256=budget.pin)
    atomically(OUT/'V81_EEA_METADATA_LAYERS.json',receipt)
    return receipt


def issued_weather(plan, budget, probe=False):
    out = OUT/'V81_WEATHER_RECEIPTS.json'
    sites = station_coords(plan)
    wx = plan['weather']
    days = [d for phase in schedule(plan).values() for d in phase]
    if len(sites)>wx['max_active_locations']:
        raise ValueError('Weather site budget differs')
    cache=private()/'weather'
    cache.mkdir(exist_ok=True)
    rows=[]
    start_guard=Lock()
    next_start=0.

    def one(day):
        nonlocal next_start
        meta=cache/f'{day}.receipt.json'
        file=cache/f'{day}.json'
        if meta.exists():
            old=json.loads(meta.read_bytes())
            if old.get('sha256') and digest(file)!=old['sha256']:
                raise ValueError('Weather cache hash mismatch')
            return old
        query=dict(latitude=','.join(str(c[0]) for c in sites.values()),longitude=','.join(str(c[1]) for c in sites.values()),
                   run=day+'T00:00',models=wx['model'],forecast_days=wx['days_per_run'],timezone='GMT',
                   hourly=','.join(WEATHER_FIELDS),wind_speed_unit='ms',cell_selection='nearest')
        with start_guard:
            if next_start>monotonic():
                sleep(next_start-monotonic())
            next_start=monotonic()+wx['min_start_spacing_seconds']
        try:
            with requests.Session() as session:
                proof,body=send(session,budget,'weather','GET',wx['endpoint']+'?'+urlencode(query),f'IFS {day}',wx['cap_bytes'])
            note=dict(**proof,origin=day,state='UNAVAILABLE',scope_sha256=budget.pin)
            if proof['code']==200 and body.startswith(b'['):
                note.update(retain(body,file,proof),state='DOWNLOADED')
        except (OSError,requests.RequestException) as exc:
            note=dict(origin=day,state='TRANSPORT_FAILED',error=type(exc).__name__,scope_sha256=budget.pin)
        atomically(meta,note)
        return note

    for day in ('2024-11-18','2025-04-02','2025-10-05'):
        rows.append(one(day))
    if not probe and sum(x['state']=='DOWNLOADED' for x in rows)>=2:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i in range(0,len(days),24):
                segment=list(pool.map(one,days[i:i+24]))
                if any(x.get('code')==429 for x in segment):
                    break
    rows=[json.loads(f.read_bytes()) for f in sorted(cache.glob('*.receipt.json'))]
    atomically(out,dict(scope_sha256=budget.pin,sites=list(sites),receipts=rows,
                       future_weather_used=False,historical_delivery_verified=False))
    return dict(attempted_origins=len(rows),downloaded_origins=sum(x['state']=='DOWNLOADED' for x in rows))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('kind')
    parser.add_argument('--wait-seconds',type=int,default=0)
    parser.add_argument('--recover',action='store_true')
    args=parser.parse_args()
    plan,budget=state()
    if args.kind in jobs(plan):
        result=run_ads(args.kind,plan,budget,args.wait_seconds,args.recover)
    elif args.kind=='sequence':
        end=monotonic()+max(args.wait_seconds,0)
        initial=OUT/'V81_POINT_2024.json'
        while not initial.exists() and monotonic()<end:
            sleep(4)
        if not initial.exists():
            raise ValueError('Initial ADS request has not reached terminal state')
        result={}
        for channel in ('point_fit','point_spring','point_autumn','regional'):
            result[channel]=run_ads(channel,plan,budget,args.wait_seconds,True)['state']
            if result[channel]!='DOWNLOADED':
                break
    elif args.kind=='eea':
        result=eea(plan,budget)
    elif args.kind in ('weather','weather_probe'):
        result=issued_weather(plan,budget,args.kind=='weather_probe')
    elif args.kind=='metadata':
        result=discover_metadata(budget)
    else:
        parser.error('unknown acquisition channel')
    print(json.dumps({k:v for k,v in result.items() if k not in ('etag','range')}))


if __name__=='__main__':
    main()
