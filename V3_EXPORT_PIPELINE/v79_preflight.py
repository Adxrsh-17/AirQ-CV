"""Read French forecast and observation availability before any V7.9 scoring."""

from datetime import UTC, date, datetime
import json
from math import cos, hypot, radians

from .v76_ads import atomically, sealed_scope
from .v76_qualification import active_position, checked_asset
from .v77_cams import OUT as V77, private as prior_private
from .v77_france_acquire import vetted_receipt
from .v78_acquisition import OUT as V78, PREFLIGHT as V78_SCOPE, private as v78_private
from .v78_roster import DAY,HOUR,V77_PLAN,inputs as previous_inputs,roster,site_inventory,support_hours,write_csv
from .v79_acquire import OUT,PREFLIGHT,private,request
from .contract import digest

GEOGRAPHY={
    'FR08614':('south',43.8344,4.374219,'Nîmes Gauzy, urban background'),
    'FR05090':('north',49.5147,0.1007,'Le Havre Ville-Haute, coastal urban background'),
    'FR19012':('north',48.386,-4.487,'Brest Macé, Atlantic urban background'),
    'FR25055':('north',49.9205,1.0479,'Normandy background reserve'),
}
NEW_GROUPS={'south':['FR08614'],'north':['FR05090','FR19012','FR25055']}


def date_groups(scope):
    groups={}
    excluded=set(scope['days_to_exclude_from_primary'])
    for phase,period in scope['dates'].items():
        windows=period if isinstance(period[0],list) else [period]
        days=set()
        for a,b in windows:
            start,end=map(date.fromisoformat,(a,b))
            days|={(start+delta*DAY).isoformat() for delta in range((end-start).days+1)}
        if phase in ('spring','autumn'):
            days-=excluded
        groups[phase]=days
    return groups


def files(scope,pin):
    prior,seal=sealed_scope(V78_SCOPE)
    yield from previous_inputs(prior,seal)
    for window in scope['windows']:
        note_path=OUT/f'V79_ADS_{window["name"]}.json'
        if not note_path.exists():
            raise ValueError('ADS forecast acquisition is still pending')
        ticket=json.loads(note_path.read_bytes())
        if ticket['scope_sha256']!=pin or ticket['state']!='DOWNLOADED':
            raise ValueError('ADS acquisition did not provide a complete archive response')
        query=request(window)
        cycles={'-'.join((query['year'][0],m,d)) for m in query['month'] for d in query['day']}
        yield checked_asset(private(),ticket),cycles


def existing_eea(site):
    plan,pin=sealed_scope(V77_PLAN)
    if site in plan['stations']['north']+plan['stations']['south']:
        receipt=vetted_receipt(V77/f'V77_EEA_{site}.json',prior_private(),pin)
        return prior_private()/receipt['file']
    return checked_asset(v78_private(),json.loads((V78/f'V78_EEA_{site}.json').read_bytes()))


def new_eea(site,uri,pin,remaining):
    import requests
    from .v76_ads import download, utcnow

    proof=OUT/f'V79_EEA_{site}.json'
    if proof.exists():
        note=json.loads(proof.read_bytes())
        if note['scope_sha256']!=pin:
            raise ValueError('New EEA receipt scope differs')
        return checked_asset(private(),note),note['bytes']
    endpoint=private()/f'{site}_E1a_PM25.parquet'
    with requests.Session() as session:
        session.auth=lambda request:request
        with session.head(uri,timeout=(10,20),allow_redirects=False) as res:
            length=int(res.headers.get('Content-Length',0))
            etag=res.headers.get('ETag')
            revision=res.headers.get('Last-Modified')
            if res.status_code!=200 or not etag or not 0<length<=remaining:
                raise ValueError('Missing EEA version metadata or observation budget exceeded')
        session.headers['If-Match']=etag
        item=download(session,uri,endpoint,length)
    if item['bytes']!=length:
        raise ValueError('Incomplete EEA data')
    proof_value=dict(**item,station=site,file=endpoint.name,etag=etag,last_modified=revision,
                     scope_sha256=pin,official_dataset='Verified EEA E1a PM2.5')
    atomically(proof,proof_value)
    return endpoint,length


def paths_for(plan):
    output={}
    for site in plan['coords_deg']:
        if site in GEOGRAPHY:
            note=json.loads((OUT/f'V79_EEA_{site}.json').read_bytes())
            output[site]=checked_asset(private(),note)
        else:
            output[site]=existing_eea(site)
    return output


def evidence(site,path,dates,values,scope):
    temporal={}
    for phase,period in scope['dates'].items():
        for i,bounds in enumerate(period if isinstance(period[0],list) else [period]):
            temporal[f'{phase}_{i}']=bounds
    eligible=support_hours(path,site,temporal)
    out=[]
    for phase,days in dates.items():
        raw=values.get((site,'raw',15),set()) & days
        mos=values.get((site,'mos',15),set()) & days
        times={day:datetime.fromisoformat(day).replace(tzinfo=UTC) for day in days}
        obs={d for d,t in times.items() if t+15*HOUR in eligible}
        exact={d for d in raw & mos & obs if all(times[d]+h*HOUR in eligible for h in (6,5,3,-18,-66))}
        out.append(dict(site=site,phase=phase,scheduled=len(days),raw=len(raw),mos=len(mos),
                        verified_targets=len(obs),full_match=len(exact),
                        floor=scope['coverage_floor'][phase],pass_gate=len(exact)>=scope['coverage_floor'][phase]))
    return out


def run():
    scope,pin=sealed_scope(PREFLIGHT)
    all_files=list(files(scope,pin))
    groups=date_groups(scope)
    point,positions,cycles=roster(all_files,[15])
    prior,_=sealed_scope(V78/'V78_BENCHMARK_PROTOCOL.json')
    archive=site_inventory()
    coords={}
    chosen={k:[] for k in NEW_GROUPS}
    counts=[]
    skipped=[]
    remaining=scope['additional_station_file_budget_bytes']
    for group,additional in NEW_GROUPS.items():
        for site in [*prior['groups'][group],*additional]:
            is_new=site in additional
            if is_new and any(s in additional for s in chosen[group]):
                continue
            if is_new:
                placement=GEOGRAPHY[site]
                c=placement[1:3]
                position=active_position(positions[site],date(2025,6,1))
                if not position or not site in archive:
                    skipped.append(dict(site=site,reason='NO_POINT_OR_E1A_IDENTITY'))
                    continue
                distance=hypot((float(position['lat'])-c[0])*111.195,
                               (float(position['lon'])-c[1])*111.195*cos(radians(c[0])))
                if distance>0.15 or any(
                    len(groups[p]&point.get((site,'raw',15),set())&point.get((site,'mos',15),set()))<n
                    for p,n in scope['coverage_floor'].items()
                ):
                    skipped.append(dict(site=site,reason='FAILED_COORDINATE_OR_FORECAST_ONLY_GATE'))
                    continue
                path,received=new_eea(site,archive[site],pin,remaining)
                remaining-=received
            else:
                c=prior['coords_deg'][site]
                path=existing_eea(site)
            rules=evidence(site,path,groups,point,scope)
            counts.extend(rules)
            if all(row['pass_gate'] for row in rules):
                chosen[group].append(site)
                coords[site]=c
            else:
                skipped.append(dict(site=site,reason='FAILED_MATCHED_SUPPORT'))
    write_csv(OUT/'V79_COVERAGE_PREFLIGHT.csv',counts)
    result=dict(scope_sha256=pin,groups=chosen,coords_deg=coords,excluded=skipped,
                qualifying_added_sites=[s for s in coords if s in GEOGRAPHY],
                matched_geographic_gate=all(len(x)>=3 for x in chosen.values()) and all(any(s in GEOGRAPHY for s in x) for x in chosen.values()),
                fresh_delivered_cycles={p:len(groups[p]&cycles.keys()) for p in ('spring','autumn')},
                national_station_roster=len({s for s,m,h in point}),preflight_uses_no_forecast_errors=True,
                coverage_sha256=digest(OUT/'V79_COVERAGE_PREFLIGHT.csv'),
                archives=[dict(file=p.name,sha256=digest(p),bytes=p.stat().st_size) for p,_ in all_files],
                new_EEA_bytes=scope['additional_station_file_budget_bytes']-remaining)
    atomically(OUT/'V79_COVERAGE_PREFLIGHT.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='archives'}))


if __name__=='__main__':
    run()
