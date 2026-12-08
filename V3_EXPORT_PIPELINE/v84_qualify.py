"""Audit retrieved emissions, gas measurement integrity and distinct onset support."""

from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
import json
from math import atan2, cos, isfinite, radians, sin, sqrt, degrees
from time import perf_counter

import numpy as np

from .v76_ads import atomically, sealed_scope
from .v76_qualification import checked_asset
from .v78_roster import write_csv
from .v84_acquire import OUT, private
from .v84_us import SCOPE


def response(key,pin):
    note=json.loads((OUT/f'V84_US_{key.upper()}_RECEIPT.json').read_bytes())
    if note['scope_sha256']!=pin:
        raise ValueError('Unexpected sample receipt')
    if note['code']!=200 or 'file' not in note:
        return None,note
    return checked_asset(private(),note).read_bytes(),note


def json_rows(body,key):
    response=json.loads(body)
    if key=='Data':
        head=response['Header'][0]
        if head['status'] not in ('Success','No data matched your selection'):
            raise ValueError('AQS request was not successful')
        data=response[key]
        if 'rows' in head and int(head['rows'])!=len(data):
            raise ValueError('AQS response row count differs')
        return data
    return response[key]


def finite(x):
    return isinstance(x,(int,float)) and isfinite(x)


def qualify_emissions(body, facility, state, period):
    slots={}
    for row in json_rows(body,'items'):
        day=date.fromisoformat(row['date'])
        hour=int(row['hour'])
        op=row['opTime']
        if (row['facilityId']!=facility or row['stateCode']!=state or
                not date.fromisoformat(period[0])<=day<=date.fromisoformat(period[1]) or
                not 0<=hour<24 or (op is not None and not 0<=op<=1)):
            raise ValueError('Wrong CEMS facility, state, hour or operating fraction')
        key=(row['unitId'],day,hour)
        if key in slots:
            raise ValueError('Repeated apportioned CEMS unit-hour')
        slots[key]=row
    flags=lambda f: Counter((r[f] or 'missing') for r in slots.values())
    full=[r for r in slots.values() if r['opTime']==1 and r['so2MassMeasureFlg']=='Measured'
          and finite(r['so2Mass']) and r['so2Mass']>=0]
    so2=[r['so2Mass'] for r in full]
    nox=[r['noxMass'] for r in full if finite(r['noxMass']) and r['noxMass']>=0]
    load=[r['grossLoad'] for r in full if finite(r['grossLoad'])]
    hour_mass=defaultdict(float)
    units=sorted({unit for unit,_,_ in slots})
    hour_groups=defaultdict(list)
    for (unit,day,hour),row in slots.items():
        hour_groups[day,hour].append(row)
    conservative=[]
    for key,values in hour_groups.items():
        if len(values)!=len(units) or any(
                not (r['opTime']==0 or (r['opTime']==1 and r['so2MassMeasureFlg']=='Measured' and finite(r['so2Mass'])
                                       and r['so2Mass']>=0))
                for r in values):
            continue
        hour_mass[key]=sum(r['so2Mass'] for r in values if r['opTime']==1)
        conservative.append(hour_mass[key])
    return dict(facility=facility,state=state,facility_name=sorted({r['facilityName'] for r in slots.values()}),
                unit_hours=len(slots),hour_groups=len(hour_groups),unit_ids=units,
                no_operation_hours=sum(r['opTime']==0 for r in slots.values()),
                fraction_operation_hours=sum(r['opTime'] not in (None,0,1) for r in slots.values()),
                missing_operation_hours=sum(r['opTime'] is None for r in slots.values()),
                so2_measure_flags=dict(flags('so2MassMeasureFlg')),nox_measure_flags=dict(flags('noxMassMeasureFlg')),
                so2_measured_full_unit_hours=len(so2),so2_full_unit_min_lb=min(so2,default=None),
                so2_full_unit_max_lb=max(so2,default=None),nox_mass_reported_on_so2_subset=len(nox),
                nox_full_unit_min_lb=min(nox,default=None),nox_full_unit_max_lb=max(nox,default=None),
                load_min_mw=min(load,default=None),load_max_mw=max(load,default=None),
                source_total_complete_hours=len(conservative),source_total_min_lb=min(conservative,default=None),
                source_total_max_lb=max(conservative,default=None),
                source_total_hourly_sd_lb=float(np.std(conservative)) if conservative else None,
                associated_stack_id_rows=sum(r['associatedStacks'] is not None for r in slots.values()),
                substituted_so2_rows=sum(n for name,n in flags('so2MassMeasureFlg').items() if 'substit' in name.casefold()),
                issued_time_evidence=False)


def site_id(row):
    return row['state_code']+row['county_code']+row['site_number']


def distance_bearing(plant, target):
    a,b=map(radians,plant); c,d=map(radians,target)
    az=degrees(atan2(sin(d-b)*cos(c),cos(a)*sin(c)-sin(a)*cos(c)*cos(d-b)))%360
    h=sin((c-a)/2)**2+cos(a)*cos(c)*sin((d-b)/2)**2
    return 12742.0176*atan2(sqrt(h),sqrt(max(0,1-h))),az


def qualify_ambient(body,cluster,period):
    groups=defaultdict(list)
    found=set()
    for r in json_rows(body,'Data'):
        label=site_id(r)
        parameter=r['parameter_code']
        local=datetime.fromisoformat(f"{r['date_local']}T{r['time_local']}")
        utc=datetime.fromisoformat(f"{r['date_gmt']}T{r['time_gmt']}")
        key=(label,parameter,r['poc'],utc)
        if (key in found or not label.startswith(cluster['state_fips']+cluster['counties'][0]) or
                not period[0]<=local.date().isoformat()<=period[1] or parameter not in ('42401','42602','42101') or
                r['sample_duration_code']!='1'):
            raise ValueError('Unregistered or duplicate ambient case')
        found.add(key)
        groups[key[:3]].append((r,(local-utc).total_seconds()/3600))
    out=[]
    for (site,parameter,poc),data in sorted(groups.items()):
        coords={(r['latitude'],r['longitude'],r['datum']) for r,_ in data}
        if len(coords)!=1:
            raise ValueError('Station coordinates changed within the pilot')
        lat,lon,datum=coords.pop()
        dist,angle=distance_bearing(cluster['coords'],(lat,lon))
        valid=[r for r,_ in data if finite(r['sample_measurement']) and r['method_type'] in ('FRM','FEM')]
        offsets=sorted({offset for _,offset in data})
        v=[r['sample_measurement'] for r in valid]
        units={r['units_of_measure'] for r,_ in data}
        if units!=({'Parts per million'} if parameter=='42101' else {'Parts per billion'}) or len(offsets)!=1:
            raise ValueError('Ambient unit or standard clock is ambiguous')
        out.append(dict(site=site,parameter=parameter,poc=poc,latitude=lat,longitude=lon,datum=datum,
                        source_distance_km=dist,source_to_receptor_bearing=angle,duration_hours=1,
                        expected_local_hours=48,returned_hours=len(data),finite_designated_method_hours=len(v),
                        exact_zeros=sum(x==0 for x in v),negative_values=sum(x<0 for x in v),unit=next(iter(units)),
                        detected_below_reporting_limit=sum(finite(r['detection_limit']) and
                            r['sample_measurement']<r['detection_limit'] for r in valid),
                        local_standard_offset=offsets[0],low=min(v,default=None),high=max(v,default=None),
                        method_codes=','.join(sorted({r['method_code'] for r,_ in data})),
                        flags=json.dumps(Counter(r['qualifier'] or 'none' for r,_ in data)),
                        last_change_dates=','.join(sorted({r['date_of_last_change'] for r,_ in data})),
                        delivery_verified=False))
    return out


def get_daily(rows,site,year):
    groups=defaultdict(dict)
    for r in rows:
        d=date.fromisoformat(r['date_local'])
        if site_id(r)!=site or r['parameter_code']!='88101' or d.year!=year:
            raise ValueError('Outside registered PM2.5 site or dates')
        event=r['event_type']
        if (r['sample_duration'] not in ('24 HOUR','24-HR BLK AVG') or
                r['validity_indicator']!='Y' or event not in ('No Events','Events Included') or
                r['units_of_measure']!='Micrograms/cubic meter (LC)' or not finite(r['arithmetic_mean']) or
                (r['observation_percent'] or 0)<75):
            continue
        key=(r['poc'],r['method_code'],r['sample_duration'])
        pair=(r['arithmetic_mean'],event)
        previous=groups[key].setdefault(d,pair)
        if previous!=pair:
            raise ValueError('Duplicated daily standards disagree on support or value')
    return groups


def onset_counts(series):
    """Require a complete risk set of the preceding two local days."""
    d=timedelta(days=1)
    risk=[]; crossing=[]
    for day,(v,_) in sorted(series.items()):
        if any(day-n*d not in series for n in (1,2)):
            continue
        if not all(series[day-n*d][0]<35 for n in (1,2)):
            continue
        risk.append(day)
        if v>=35:
            crossing.append(day)
    groups=[]
    last=None
    for day in crossing:
        if last is None or (day-last).days>7:
            groups.append(day)
        last=day
    return dict(valid_days=len(series),asof_risk_days=len(risk),crossing_days=len(crossing),
                episode_count=len(groups),episode_dates=[d.isoformat() for d in groups],
                any_event_flag_days=sum(e=='Events Included' for _,e in series.values()))


def run():
    start=perf_counter()
    scope,pin=sealed_scope(SCOPE)
    alt,_=sealed_scope(OUT/'V84_US_RECOVERY.json')
    station,station_pin=sealed_scope(OUT/'V84_ONSET_STATION_SCOPE.json')
    emissions=[]; ambient=[]; onsets=[]
    for name,d in scope['clusters'].items():
        supplier='cems_gibson_6113' if name=='gibson' else 'cems_mercer'
        raw,_=response(supplier,pin)
        source=alt['corrected_facility'].get(name,d['facility_id'])
        if raw:
            emissions.append(dict(cluster=name,**qualify_emissions(raw,source,d['state'],scope['source_window_local_standard'])))
        data,_=response(f'aqs_{name}_county',pin)
        if data:
            ambient.extend(dict(cluster=name,**r) for r in qualify_ambient(data,d,scope['source_window_local_standard']))
    for name,site in station['sites'].items():
        for year in scope['onset']['years']:
            data,note=response(f'{name}_station_{year}',station_pin)
            if data is None:
                onsets.append(dict(site=site,year=year,download_state='CAPPED_OR_UNAVAILABLE',poc=None,method=None,
                                   valid_days=None,coverage_fraction=None,asof_risk_days=None,crossing_days=None,
                                   episode_count=None,episode_dates=None,any_event_flag_days=None))
                continue
            series=get_daily(json_rows(data,'Data'),site,year)
            key=max(sorted(series),key=lambda k:len(series[k]))
            stats=onset_counts(series[key])
            days=(date(year+1,1,1)-date(year,1,1)).days
            stats['episode_dates']=';'.join(stats['episode_dates'])
            onsets.append(dict(site=site,year=year,download_state='QUALIFIED_DAILY_SAMPLE',
                               poc=key[0],method=key[1],coverage_fraction=stats['valid_days']/days,**stats))
    raw,_=response('gfs_idx',pin)
    forecast=raw.decode('ascii').splitlines()
    fields_checked={name:sum(f':{name}:' in row and 'd=2024070106' in row for row in forecast)
                    for name in ('UGRD:10 m above ground','VGRD:10 m above ground','HPBL:surface','APCP:surface')}
    write_csv(OUT/'V84_CEMS_QUALIFICATION.csv',emissions)
    write_csv(OUT/'V84_AQS_GAS_QUALIFICATION.csv',ambient)
    write_csv(OUT/'V84_PM_ONSET_SUPPORT.csv',onsets)
    proof=dict(scope_sha256=pin,source_cluster_candidates=len(emissions),ambient_series=len(ambient),
               onset_station_years_retrieved=sum(x['download_state']=='QUALIFIED_DAILY_SAMPLE' for x in onsets),
               gfs_archived_cycle_fields=fields_checked,gfs_sample_grid_resolution_degrees=.25,
               met_payloads_used=0,paired_background_values=0,verified_emissions_release_records=0,
               qualified_full_source_receptor_experiments=0,fitted_models=0,protected_target_access=False,
               elapsed_seconds=perf_counter()-start)
    atomically(OUT/'V84_US_QUALIFICATION.json',proof)
    return proof


if __name__=='__main__':
    print(json.dumps(run()))
