"""Validate forecast station clocks and assemble chronologically bounded gas panels."""

from collections import defaultdict
import csv
from datetime import UTC, datetime, timedelta
from io import TextIOWrapper
import json
from math import cos, hypot, isfinite, radians, sin
import re
from zipfile import ZipFile

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .contract import digest
from .v76_ads import atomically, sealed_scope
from .v76_qualification import HOUR, active_position, checked_asset
from .v78_profile import read_messages
from .v78_roster import write_csv
from .v79_benchmark import LAGS
from .v80_qualify import archived_hour, clock, codec, field
from .v81_acquire import OUT, WEATHER_FIELDS, ads_final, eea_path, gas_roster, inspect_cached, private, schedule, state, station_coords

MEMBER=re.compile(r'(raw|mos)_D([01])_NO2_hourly_(\d{4}-\d{2}-\d{2})_FR\.csv')
BASE_COLUMNS=['Samplingpoint','Pollutant','Unit','AggType','Start','End','Validity','Verification','Value']
SCORED=('spring','autumn')
SCORE_PROTOCOL=OUT/'V81_EVALUATION_PROTOCOL.json'


def point_archive(path, expected, coords, leads):
    points={}
    places=defaultdict(list)
    members=set()
    with ZipFile(path) as archive:
        entries=archive.infolist()
        if len(entries)>4*len(expected)+1 or sum(e.file_size for e in entries)>180_000_000:
            raise ValueError('Point archive structure exceeds scope')
        for item in entries:
            match=MEMBER.fullmatch(item.filename)
            with archive.open(item) as stream:
                rows=csv.DictReader(TextIOWrapper(stream,encoding='utf-8-sig'),delimiter=';')
                if not match:
                    if places or not re.fullmatch(r'station_list_\d{8}\.csv',item.filename):
                        raise ValueError('Unexpected point member')
                    for row in rows:
                        if row['id'] in coords:
                            places[row['id']].append(row)
                    continue
                product, part, day=match.groups()
                member=(product,part,day)
                if day not in expected or member in members:
                    raise ValueError('Unregistered or repeated forecast member')
                members.add(member)
                start=datetime.fromisoformat(day)
                for row in rows:
                    site=row['station_id']
                    if site not in coords:
                        continue
                    step=int(row['lead_time_hour'])
                    if row['species']!='NO2' or step//24!=int(part) or datetime.fromisoformat(row['datetime'])!=start+step*HOUR:
                        raise ValueError('CAMS pollutant or valid-time header differs')
                    if step not in leads:
                        continue
                    key=(day,site,step,product)
                    if key in points:
                        raise ValueError('Duplicate point forecast case')
                    v=row[f'conc_{product}_micrograms_per_m3']
                    if v and isfinite(float(v)):
                        points[key]=float(v)
    rejected=set()
    for day,site,step,product in tuple(points):
        valid=(datetime.fromisoformat(day)+step*HOUR).date()
        location=active_position(places[site],valid)
        a,b=coords[site]
        if not location or hypot((float(location['lat'])-a)*111195,(float(location['lon'])-b)*111195*cos(radians(a)))>150:
            rejected.add((site,day))
            del points[day,site,step,product]
    return points,dict(members=len(members),days=len({d for _,_,d in members}),coordinate_epochs={k:len(v) for k,v in places.items()},
                       rejected_site_dates=sorted(rejected))


def grid_archive(path, days, roster):
    api=codec()
    result=defaultdict(dict)
    ids=set()
    coded={4:'CO',8:'SO2'}
    positions={}
    for message in read_messages(api,path):
        start,step,_=clock(api,message)
        day=start.date().isoformat()
        key=field(api,message,'constituentType')
        shape=tuple(field(api,message,k) for k in ('centre','subCentre','discipline','parameterCategory','parameterNumber','level'))
        if day not in days or start.hour!=0 or step!=15 or key not in coded or shape!=('lfpw',2,0,20,0,0):
            raise ValueError('Regional gas message is outside registered type, species or clock')
        name=coded[key]
        if (name,day) in ids:
            raise ValueError('Duplicate regional gas message')
        ids.add((name,day))
        if not np.allclose([field(api,message,'iDirectionIncrementInDegrees'),field(api,message,'jDirectionIncrementInDegrees')],.1):
            raise ValueError('Unexpected regional grid')
        for site,item in roster.items():
            if name not in item['species']:
                continue
            point=api.codes_grib_find_nearest(message,*item['coords'])[0]
            if point['distance']>12 or not isfinite(point['value']):
                continue
            positions[site]=[point['lat'],point['lon'],point['distance']]
            result[name][day,site,15,'raw']=float(point['value'])*1e9
    return dict(result),dict(fields=len(ids),species=sorted({p for p,_ in ids}),grid_positions=positions)


def observation_hours(path, site, species, plan, materialize):
    if path is None:
        return {}
    filters=[]
    for first,last in plan['periods'].values():
        lo=datetime.fromisoformat(first)-timedelta(days=4)
        hi=datetime.fromisoformat(last)+2*timedelta(days=1)
        filters.append([('End','>=',lo),('End','<',hi)])
    table=pq.read_table(path,columns=BASE_COLUMNS,filters=filters)
    present=pc.fill_null(pc.is_finite(table['Value']),False).to_pylist()
    if not materialize:
        table=table.drop(['Value'])
    result={}
    for item,usable in zip(table.to_pylist(),present,strict=True):
        if usable:
            if not materialize:
                item['Value']=0.0  # Only interval and eligibility metadata, no station values.
            record=archived_hour(item,site,species)
            if record:
                when,value=record
                if when in result:
                    raise ValueError('Repeated reported station interval')
                result[when]=value
    return result


def weather_features(site, day, lead, station, entry):
    hour=9+lead
    origin=datetime.fromisoformat(day)
    variables=entry['hourly']
    if entry['utc_offset_seconds']!=0 or hypot((station[0]-entry['latitude'])*111.195,
                                              (station[1]-entry['longitude'])*111.195*cos(radians(station[0])))>15:
        raise ValueError(f'Invalid forecast place or UTC metadata for {site}')
    if any(entry['hourly_units'].get(k)!=v for k,v in WEATHER_FIELDS.items()):
        raise ValueError('Weather unit mismatch')
    by_time={d:i for i,d in enumerate(variables['time'])}
    if len(by_time)!=len(variables['time']):
        raise ValueError('Duplicate forecast clock')
    anchors=[(origin+j*HOUR).isoformat(timespec='minutes') for j in range(10,hour+1)]
    if not all(k in by_time for k in anchors):
        return None
    columns={k:np.asarray([variables[k][by_time[a]] for a in anchors],dtype=float) for k in WEATHER_FIELDS}
    if not all(np.isfinite(v).all() for v in columns.values()) or np.any(columns['precipitation']<0):
        return None
    wind=columns['wind_speed_10m']; angle=np.deg2rad(columns['wind_direction_10m'])
    blh=columns['boundary_layer_height']; solar=columns['shortwave_radiation']
    # Wind vectors are east/north flow. Intermediate forecasts were available in the same archive vintage.
    return (float(blh[-1]),float(np.mean(blh*wind)),float(np.mean(wind)),float(np.mean(-wind*np.sin(angle))),
            float(np.mean(-wind*np.cos(angle))),float(columns['temperature_2m'][-1]),
            float(np.mean(columns['relative_humidity_2m'])),float(np.mean(solar)),
            float(np.sum(columns['precipitation'])),float(columns['surface_pressure'][-1]))


def weather(plan, pin, leads):
    receipt=OUT/'V81_WEATHER_RECEIPTS.json'
    if not receipt.exists():
        return {},dict(available_origins=0,qualified_site_horizon_rows=0)
    proof=json.loads(receipt.read_bytes())
    sites=station_coords(plan)
    if proof['scope_sha256']!=pin or proof['sites']!=list(sites):
        raise ValueError('Weather/binding scope differs')
    lookup={}
    for row in proof['receipts']:
        if row['state']!='DOWNLOADED':
            continue
        day=row['origin']
        file=checked_asset(private()/'weather',row)
        cells=json.loads(file.read_bytes())
        for (site,coords),entry in zip(sites.items(),cells,strict=True):
            for lead in leads:
                checked=weather_features(site,day,lead,coords,entry)
                if checked is not None:
                    lookup[day,site,lead]=checked
    return lookup,dict(available_origins=len({d for d,_,_ in lookup}),qualified_site_horizon_rows=len(lookup))


def build(plan,budget,materialize):
    phases=schedule(plan)
    coords=station_coords(plan)
    point={}
    delivered={}
    activated=plan['lead_definition']['point_decision_h']
    hsteps={9+h for h in activated}
    for name,(year,months) in plan['point_batches'].items():
        note=inspect_cached(ads_final(name),budget)
        if not note or note['state']!='DOWNLOADED':
            delivered[name]=dict(state=note['state'] if note else 'PENDING')
            continue
        expected={f'{year}-{m}-{d:02}' for m in months for d in range(1,32)}
        extra,inventory=point_archive(checked_asset(private(),note),expected,coords,hsteps)
        if point.keys()&extra.keys():
            raise ValueError('Duplicate between files')
        point.update(extra)
        delivered[name]=inventory
    old=inspect_cached(ads_final('regional'),budget)
    gases=gas_roster(plan)
    raw={}
    if old and old['state']=='DOWNLOADED':
        allowed={d for lo,hi in plan['periods'].values() for d in make_dates(lo,hi)}
        raw,inventory=grid_archive(checked_asset(private(),old),allowed,gases)
        delivered['regional']=inventory
    elif old:
        delivered['regional']=dict(state=old['state'])
    wx,weather_proof=weather(plan,budget.pin,activated)
    panels={}
    obs_hashes={}
    for species in ('NO2','CO','SO2'):
        groups={site:zone for zone,roster in plan['station_groups'].items() for site in roster} if species=='NO2' else {
            site:data['zone'] for site,data in gases.items() if species in data['species']}
        observation={}
        ozone={}
        for site in groups:
            path=eea_path(site,species,budget)
            observation[site]=observation_hours(path,site,species,plan,materialize)
            if path:
                obs_hashes[f'{species}:{site}']=digest(path)
            if species=='NO2':
                oz=eea_path(site,'O3',budget)
                ozone[site]=observation_hours(oz,site,'O3',plan,materialize)
                if oz:
                    obs_hashes[f'O3:{site}']=digest(oz)
        competitor=point if species=='NO2' else raw.get(species,{})
        for phase,days in phases.items():
            for lead in activated if species=='NO2' else (6,):
                panels[species,phase,lead]=matched(days,lead,groups,observation,ozone,competitor,wx,species)
    return panels,dict(source_inventory=delivered,weather=weather_proof,observation_sha256=obs_hashes)


def make_dates(lo,hi):
    start,end=map(datetime.fromisoformat,(lo,hi))
    return [(start+timedelta(days=i)).date().isoformat() for i in range((end-start).days+1)]


def matched(days,lead,groups,observation,ozone,competitor,wx,species):
    rows=[]
    for day in days:
        origin=datetime.fromisoformat(day).replace(tzinfo=UTC)
        valid_hour=9+lead
        h=tuple(LAGS)+(valid_hour-(24 if valid_hour-24<=6 else 48),)
        history={s:tuple(o.get(origin+n*HOUR) for n in h) for s,o in observation.items()}
        for site,z in groups.items():
            hist=history[site]
            y=observation[site].get(origin+valid_hour*HOUR)
            raw=competitor.get((day,site,valid_hour,'raw'))
            mos=competitor.get((day,site,valid_hour,'mos')) if species=='NO2' else raw
            if any(x is None for x in (*hist,y,raw,mos)):
                continue
            peers=[v[0] for s,v in history.items() if groups[s]==z and s!=site and v[0] is not None]
            ox=ozone.get(site,{})
            recent_o3=tuple(ox.get(origin+lag*HOUR) for lag in (6,5,3,-18))
            # Weekday and season are known at decision time; ozone is historical station data only.
            angle=2*np.pi*(origin.timetuple().tm_yday-1)/365.25
            timing=(float(origin.weekday()>=5),float(sin(angle)),float(cos(angle)))
            rows.append(dict(issue=day,site=site,zone=z,y=y,raw=raw,mos=mos,lead=lead,history=hist,
                             peer=float(np.median(peers)) if peers else hist[0],peer_count=len(peers),timing=timing,
                             weather=wx.get((day,site,lead)),ozone=recent_o3 if None not in recent_o3 else None,
                             alternate=observation[site].get(origin+(valid_hour+1)*HOUR)))
    return rows


def masks(panels,plan):
    floors=plan['availability_gate']['site_min_days_by_phase']
    out=[]
    admitted={}
    for species in ('NO2','CO','SO2'):
        hs=sorted({h for p,_,h in panels if p==species})
        for lead in hs:
            groups={r['site']:r['zone'] for p,f,h in panels if p==species and h==lead for r in panels[p,f,h]}
            min_per_zone=2 if species=='NO2' else 1
            for panel in ('primary','weather','ozone') if species=='NO2' else ('primary',):
                out_groups=defaultdict(list)
                for site,zone in sorted(groups.items()):
                    counts={f:sum(r['site']==site and (panel=='primary' or r[panel] is not None) for r in panels[species,f,lead])
                            for f in floors}
                    gate=all(counts[f]>=n for f,n in floors.items())
                    if gate:
                        out_groups[zone].append(site)
                    out.append(dict(species=species,lead=lead,panel=panel,site=site,zone=zone,**counts,matched_gate=gate))
                if all(len(out_groups[z])>=min_per_zone for z in ('north','south')):
                    admitted[f'{species}:{lead}:{panel}']=dict(out_groups)
    return out,admitted


def preflight():
    plan,budget=state()
    panels,lineage=build(plan,budget,False)
    coverage,admitted=masks(panels,plan)
    if coverage:
        write_csv(OUT/'V81_MATCHED_COVERAGE.csv',coverage)
    proof=dict(scope_sha256=budget.pin,active_panels=admitted,**lineage,
               observation_numerical_values_materialized=False,preflight_uses_no_error=True)
    atomically(OUT/'V81_PREFLIGHT.json',proof)
    print(json.dumps(dict(active={k:sum(map(len,v.values())) for k,v in admitted.items()},weather=lineage['weather'],sources=list(lineage['source_inventory']))))


if __name__=='__main__':
    preflight()
