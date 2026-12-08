"""Preflight French CAMS and E1a support without extracting prediction errors."""

from collections import defaultdict
import csv
from datetime import UTC, date, datetime, timedelta
from io import TextIOWrapper
import json
from math import cos, hypot, isfinite, radians
from pathlib import PurePosixPath
import re
from urllib.parse import urlsplit
from zipfile import ZipFile

import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests

from .contract import digest
from .v76_ads import atomically, download, sealed_scope, utcnow
from .v76_qualification import active_position, checked_asset
from .v77_cams import OUT as V77, private as v77_private
from .v77_france_acquire import PLAN as V77_PLAN, dates, schedule, vetted_receipt
from .v77_french_benchmark import MEMBER
from .v78_acquisition import OUT, PREFLIGHT, private

HOUR=timedelta(hours=1)
DAY=timedelta(days=1)


def inputs(scope,seal,require_extension=True):
    plan,prior_pin=sealed_scope(V77_PLAN)
    for i,(_,cycles) in enumerate(schedule(plan),1):
        record=vetted_receipt(V77/f'V77_FRANCE_BATCH_{i}.json',v77_private(),prior_pin)
        yield v77_private()/record['file'],cycles
    for window in scope['windows']:
        receipt=OUT/f'V78_ADS_{window["name"]}.json'
        if not receipt.exists():
            if window['name']=='winter_extension' and require_extension:
                raise ValueError('The winter extension is awaiting the provider')
            continue
        record=json.loads(receipt.read_bytes())
        if record['scope_sha256']!=seal:
            raise ValueError('Supplemental forecast scope differs')
        if record['state']=='DOWNLOADED':
            yield checked_asset(private(),record),{'-'.join((window['year'],window['month'],d)) for d in window['days']}


def roster(archives,leads):
    forecasts=defaultdict(set)
    positions=defaultdict(list)
    cycles=defaultdict(set)
    for path,allowed in archives:
        with ZipFile(path) as archive:
            if sum(z.file_size for z in archive.infolist())>110_000_000:
                raise ValueError('Forecast archive exceeds expansion bounds')
            for member in archive.namelist():
                match=MEMBER.fullmatch(member)
                with archive.open(member) as stream:
                    rows=csv.DictReader(TextIOWrapper(stream,encoding='utf-8-sig'),delimiter=';')
                    if not match:
                        if not re.fullmatch(r'station_list_\d{8}\.csv',member):
                            raise ValueError('Unexpected forecast asset')
                        for row in rows:
                            if row not in positions[row['id']]:
                                positions[row['id']].append(row)
                        continue
                    method,band,cycle=match.groups()
                    if cycle not in allowed or (method,band) in cycles[cycle]:
                        raise ValueError('Out-of-scope or duplicate cycle member')
                    cycles[cycle].add((method,band))
                    eligible={str(lead) for lead in leads if lead//24==int(band)}
                    for row in rows:
                        if row['lead_time_hour'] not in eligible:
                            continue
                        value=row[f'conc_{method}_micrograms_per_m3']
                        if value and isfinite(float(value)):
                            forecasts[row['station_id'],method,int(row['lead_time_hour'])].add(cycle)
    return forecasts,positions,cycles


def blocks():
    prior,_=sealed_scope(V77_PLAN)
    return dict(fit=prior['dates']['training'][0],calibration=prior['dates']['training'][1],
                winter=['2024-12-18',prior['dates']['winter'][0][1]], summer=prior['dates']['summer'][0])


def available_days(window,lead):
    # Require the entire target hour inside its registered block.
    finish=datetime.fromisoformat(window[1]).replace(tzinfo=UTC)+DAY
    return {d for d in dates([window]) if datetime.fromisoformat(d).replace(tzinfo=UTC)+(9+lead)*HOUR<=finish}


def site_inventory():
    raw=v77_private()/'eea_verified_PM25_inventory.csv'
    proof=json.loads((V77/'V77_EEA_INVENTORY.json').read_bytes())
    if digest(raw)!=proof['sha256']:
        raise ValueError('Verified station inventory differs')
    out={}
    with raw.open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.reader(stream):
            for value in row:
                uri=urlsplit(value)
                match=re.fullmatch(r'SPO-(FR\d{5})_6001\.parquet',PurePosixPath(uri.path).name)
                if match:
                    if uri.scheme!='https' or not uri.hostname or not uri.hostname.endswith('.blob.core.windows.net') or uri.username:
                        raise ValueError('Unexpected archive host')
                    if uri.path!=f'/airquality-p-e1a/FR/{match.group(0)}' or match.group(1) in out:
                        raise ValueError('Unexpected archive path or duplicate')
                    out[match.group(1)]=value
    return out


def support_hours(path,site,periods):
    """Read explicit validity and presence only; do not materialize concentrations."""
    windows=[]
    for start,end in periods.values():
        windows.append([('End','>=',datetime.fromisoformat(start)-3*DAY),
                        ('End','<=',datetime.fromisoformat(end)+DAY+HOUR)])
    table=pq.read_table(path,columns=['Samplingpoint','Pollutant','Unit','AggType','Start','End','Validity','Verification','Value'],
                        filters=windows)
    mask=pc.is_valid(table['Value'])
    slots=set()
    for row in table.drop_columns(['Value']).filter(mask).to_pylist():
        if row['Samplingpoint']!=f'FR/SPO-{site}_6001' or row['Pollutant']!=6001 or row['Unit']!='ug.m-3':
            raise ValueError('Point, pollutant or unit differs in E1a data')
        if row['AggType']!='hour' or row['Validity']!=1 or row['Verification']!=1:
            continue
        if row['End']-row['Start']!=HOUR:
            raise ValueError('Verified hour boundaries differ')
        when=row['End']
        when=(when-HOUR).replace(tzinfo=UTC) if when.tzinfo is None else when.astimezone(UTC)
        if when in slots:
            raise ValueError('Duplicate verified interval')
        slots.add(when)
    return slots


def country_tables(values,positions,cycles,scopes,sites):
    out=[]
    leads=scopes['lead_hours']
    periods=blocks()
    for name in sorted({s for s,_,_ in values}):
        pos=active_position(positions[name],date(2025,1,1))
        row=dict(site=name,eea_archive_available=name in sites,latitude=pos['lat'] if pos else '',
                 longitude=pos['lon'] if pos else '',elevation_m=pos['alt'] if pos else '')
        for fold,window in periods.items():
            for lead in leads:
                possible=available_days(window,lead)
                for method in ('raw','mos'):
                    row[f'{fold}_{lead}_{method}']=len(possible & values.get((name,method,lead+9),set()))
                pair=possible & values.get((name,'raw',lead+9),set()) & values.get((name,'mos',lead+9),set())
                row[f'{fold}_{lead}_pair']=len(pair)
        out.append(row)
    return out


def candidate_rank(rows,positions,scope):
    old=active_position(positions['FR03027'],date(2025,1,1))
    lat,lon,alt=map(float,(old['lat'],old['lon'],old['alt']))
    permanent={'FR03027','FR03070','FR03080','FR21001','FR21038','FR21050','FR03014','FR03043'}
    ranked=[]
    for row in rows:
        site=row['site']
        mins={fold:min(row[f'{fold}_{h}_pair'] for h in scope['lead_hours']) for fold in blocks()}
        if (site in permanent or not row['eea_archive_available'] or not row['latitude'] or not row['elevation_m']
                or any(mins[f]<scope['support_floor'] for f in ('winter','summer'))
                or any(mins[f]<scope['review_minimum_training_and_calibration_joint_days_each'] for f in ('fit','calibration'))):
            continue
        a,b,z=map(float,(row['latitude'],row['longitude'],row['elevation_m']))
        km=hypot((a-lat)*111.195,(b-lon)*111.195*cos(radians(lat)))
        if km>200:
            continue
        active=[active_position(positions[site],date.fromisoformat(clock))
                for clock in ('2024-06-01','2024-12-18','2025-02-28','2025-08-31')]
        if any(p is None for p in active) or any(
            hypot((float(p['lat'])-a)*111.195,(float(p['lon'])-b)*111.195*cos(radians(a)))>0.150
            for p in active
        ):
            continue
        ranked.append(dict(site=site,latitude=a,longitude=b,elevation_m=z,distance_to_plan_km=km,
                           ranking_score=km+0.10*abs(z-alt),forecast_only_minimum=mins))
    return sorted(ranked,key=lambda row:(row['ranking_score'],row['site']))


def acquisition_for_candidate(site,uri,remaining,pin):
    filename=f'{site}_E1a_PM25.parquet'
    path=private()/filename
    receipt=OUT/f'V78_EEA_{site}.json'
    if receipt.exists():
        result=json.loads(receipt.read_bytes())
        checked_asset(private(),result)
        return result
    with requests.Session() as session:
        session.auth=lambda request:request
        with session.head(uri,timeout=(10,20),allow_redirects=False) as head:
            length=int(head.headers.get('Content-Length','0'))
            etag=head.headers.get('ETag')
            if head.status_code!=200 or not etag or not 0<length<=remaining:
                raise ValueError('No stable E1a asset or scope byte cap exceeded')
            release=head.headers.get('Last-Modified')
        session.headers['If-Match']=etag
        result=download(session,uri,path,length)
    if result['bytes']!=length:
        raise ValueError('EEA asset length differs')
    proof=dict(**result,station=site,file=filename,etag=etag,last_modified=release,scope_sha256=pin,
               source='EEA E1a archive')
    atomically(receipt,proof)
    return proof


def observation_support(files,values,scope):
    out=[]
    periods=blocks()
    for site,file in files.items():
        found=support_hours(file,site,periods)
        for fold,window in periods.items():
            for lead in scope['lead_hours']:
                days=available_days(window,lead)
                eligible={d for d in days if datetime.fromisoformat(d).replace(tzinfo=UTC)+(9+lead)*HOUR in found}
                both=eligible & values.get((site,'raw',lead+9),set()) & values.get((site,'mos',lead+9),set())
                history={d for d in both if all(datetime.fromisoformat(d).replace(tzinfo=UTC)+h*HOUR in found
                                               for h in (6,5,3,-18,-66))}
                out.append(dict(site=site,fold=fold,lead_hours=lead,scheduled=len(days),eligible_observation=len(eligible),
                                paired_external=len(both),paired_history=len(history)))
    return out


def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    scope,seal=sealed_scope(PREFLIGHT)
    plan,pin=sealed_scope(V77_PLAN)
    completed=list(inputs(scope,seal))
    values,positions,cycles=roster(completed,[9+h for h in scope['lead_hours']])
    sources=site_inventory()
    original=plan['stations']['south']+plan['stations']['north']
    files={s:v77_private()/vetted_receipt(V77/f'V77_EEA_{s}.json',v77_private(),pin)['file'] for s in original}
    country=country_tables(values,positions,cycles,scope,sources)
    ranked=candidate_rank(country,positions,scope)
    write_csv(OUT/'V78_NATIONAL_FORECAST_ROSTER.csv',country)
    capture=[dict(day=d,complete_members=len(items),source='V77_CACHE' if d[:7]!='2024-12' else 'V78_SUPPLEMENT')
             for d,items in sorted(cycles.items())]
    write_csv(OUT/'V78_CYCLE_COVERAGE.csv',capture)
    all_original=set().union(*(dates(windows) for windows in plan['dates'].values()))
    summary=dict(scope_sha256=seal,national_sites=len(country),ranked_candidates=ranked,
                 original_days_returned=len(all_original & cycles.keys()),
                 original_days_missing=sorted(all_original-cycles.keys()),december_returned=sum(d[:7]=='2024-12' for d in cycles),
                 forecast_archives=[dict(file=path.name,sha256=digest(path),bytes=path.stat().st_size) for path,_ in completed],
                 numeric_targets_materialized_for_selection=False,forecast_errors_used=False)
    atomically(OUT/'V78_ROSTER_PREFLIGHT.json',summary)
    write_csv(OUT/'V78_ORIGINAL_STATION_SUPPORT.csv',observation_support(files,values,scope))
    return summary


def qualify_nearest():
    scope,seal=sealed_scope(PREFLIGHT)
    plan,pin=sealed_scope(V77_PLAN)
    candidate=json.loads((OUT/'V78_ROSTER_PREFLIGHT.json').read_bytes())['ranked_candidates'][0]
    site=candidate['site']
    station,=json.loads((OUT/'V78_NEAREST_STATION_METADATA.json').read_bytes())['data']['stations']
    channel=station['variables']['39']
    if (site!=station['id_station'] or not channel['en_service'] or channel['label']!='PM2.5'
            or channel['date_debut'][:10]>'2024-06-01'
            or max(abs(station[k]-candidate[k]) for k in ('latitude','longitude'))>0.0001):
        raise ValueError('Candidate regulatory site or PM2.5 channel not corroborated')
    uri=site_inventory()[site]
    record=acquisition_for_candidate(site,uri,scope['observation_candidate_bytes_total_limit'],seal)
    sites=[site,'FR03070','FR03080',*plan['stations']['north']]
    original={s:v77_private()/vetted_receipt(V77/f'V77_EEA_{s}.json',v77_private(),pin)['file'] for s in sites[1:]}
    original[site]=private()/record['file']
    pairs,_,_=roster(inputs(scope,seal),[9+h for h in scope['lead_hours']])
    counts=observation_support(original,pairs,scope)
    for row in counts:
        row['threshold']=scope['support_floor'] if row['fold'] in ('winter','summer') else scope['review_minimum_training_and_calibration_joint_days_each']
        row['pass']=row['paired_history']>=row['threshold']
    write_csv(OUT/'V78_CANDIDATE_MATCHED_SUPPORT.csv',counts)
    return dict(scope_sha256=seal,site=site,observation_values_used_for_selection=False,forecast_errors_used=False,
                tests=[row for row in counts if not row['pass']],rural_site='Observatoire de Haute-Provence',
                coords=dict(latitude=station['latitude'],longitude=station['longitude']),
                benchmark_support_gate=all(row['pass'] for row in counts),
                support_sha256=digest(OUT/'V78_CANDIDATE_MATCHED_SUPPORT.csv'),EEA_bytes=record['bytes'])


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--qualify-nearest',action='store_true')
    args=cli.parse_args()
    if args.qualify_nearest:
        result=qualify_nearest()
        atomically(OUT/'V78_MATCHED_PREFLIGHT.json',result)
        print(json.dumps(result))
    else:
        result=run()
        print(json.dumps({k:v for k,v in result.items() if k not in ('forecast_archives','ranked_candidates')}))
        print(result['ranked_candidates'][:8])
