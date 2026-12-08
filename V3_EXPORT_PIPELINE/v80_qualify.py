"""Decode V8.0 forecast payloads, qualify station hours and build matched evidence."""

import argparse
from collections import defaultdict
import csv
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from io import TextIOWrapper
import json
from math import cos, hypot, isfinite, radians
from statistics import mean
import sys
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq

from .contract import digest
from .v76_ads import atomically, sealed_scope
from .v76_qualification import HOUR, active_position, checked_asset
from .v78_acquisition import private as codec_root
from .v78_profile import read_messages
from .v78_roster import write_csv
from .v80_acquire import CODES, OUT, PROTOCOL, cached_pm25, private

COORDS={'FR03043':(43.30528,5.39471),'FR21001':(49.19245,-.391142),'FR05090':(49.5147,.1007)}
POINT_SPECIES={'NO2':'NO2','O3':'O3','PM10':'PM10','PM25':'PM2.5'}
REGIONAL={4:'CO',5:'NO2',8:'SO2'}
COLUMNS={'tcno2':('NO2','kg m**-2',.0460055),'tcco':('CO','kg m**-2',.0280101),
         'tcso2':('SO2','kg m**-2',.064064),'blh':('boundary_layer_height','m',None),
         'suaod550':('sulphate_AOD','~',None)}
GFS={'TMP':('t','K'),'RH':('r','%'),'HGT':('gh','gpm'),'UGRD':('u','m s**-1'),'VGRD':('v','m s**-1')}


def archived_hour(row,site,species):
    code=CODES[species]
    expected_unit='mg.m-3' if species=='CO' else 'ug.m-3'
    if (row['Samplingpoint']!=f'FR/SPO-{site}_{code}' or row['Pollutant']!=code or row['Unit']!=expected_unit):
        raise ValueError('EEA identity or source unit differs')
    a,b=row['Start'],row['End']
    if a.tzinfo is None and b.tzinfo is None:
        # Pinned E1a storage convention verified against original station time in V7.7.
        b_utc=(b-HOUR).replace(tzinfo=UTC)
    elif a.tzinfo is not None and b.tzinfo is not None:
        b_utc=b.astimezone(UTC)
    else:
        raise ValueError('Mixed timezone semantics')
    if row['AggType']!='hour' or b-a!=HOUR or b_utc.minute or b_utc.second:
        return None
    value=row['Value']
    if row['Validity']!=1 or row['Verification']!=1 or value is None or not isfinite(float(value)):
        return None
    return b_utc,float(value)*(1000 if species=='CO' else 1)


def receipt(name,pin):
    path=OUT/name
    if not path.exists():
        return None,None
    note=json.loads(path.read_bytes())
    if note['scope_sha256']!=pin:
        raise ValueError('Source receipt does not match the scope')
    return note,checked_asset(private(),note) if note['state']=='DOWNLOADED' else None


def observations(scope,pin,scheduled):
    wanted={datetime.fromisoformat(d).replace(tzinfo=UTC)+h*HOUR
            for d in scheduled for h in (6,12,13,15,16,21,22)}
    limits=[]
    for day in sorted(scheduled):
        start=datetime.fromisoformat(day)
        limits.append([('End','>=',start+6*HOUR),('End','<=',start+23*HOUR)])
    admitted={}
    summaries=[]
    for site,item in scope['observations']['sites'].items():
        for species in item['species']:
            if species=='PM25':
                try:
                    path=cached_pm25(site)
                except FileNotFoundError:
                    note,path=receipt(f'V80_EEA_{site}_{species}.json',pin)
                else:
                    note={'code':200}
            else:
                note,path=receipt(f'V80_EEA_{site}_{species}.json',pin)
            hours={}
            if path:
                names=['Samplingpoint','Pollutant','Unit','AggType','Start','End','Validity','Verification','Value']
                table=pq.read_table(path,columns=names,filters=limits)
                for row in table.to_pylist():
                    record=archived_hour(row,site,species)
                    if record is None or record[0] not in wanted:
                        continue
                    when,value=record
                    if when in hours:
                        raise ValueError('Duplicate verified station hour')
                    hours[when]=value
            admitted[site,species]=hours
            summaries.append(dict(site=site,species=species,source_status=note['code'] if note else 'UNRUN',
                                  archive_sha256=digest(path) if path else '',eligible_sample_hours=len(hours),
                                  expected_sample_hours=len(wanted),negative_values=sum(x<0 for x in hours.values()),
                                  exact_zero_values=sum(x==0 for x in hours.values()),target_unit='ug m-3'))
    return admitted,summaries


def point_forecasts(path,days,steps):
    locations=defaultdict(list)
    result={}
    roster=defaultdict(set)
    members=set()
    with ZipFile(path) as archive:
        entries=archive.infolist()
        if len(entries)>1+len(days)*8 or sum(x.file_size for x in entries)>100_000_000:
            raise ValueError('Point forecast archive size or member count is out of scope')
        for item in entries:
            with archive.open(item) as raw:
                rows=csv.DictReader(TextIOWrapper(raw,encoding='utf-8-sig'),delimiter=';')
                if item.filename.startswith('station_list_'):
                    for row in rows:
                        if row['id'] in COORDS:
                            locations[row['id']].append(row)
                    continue
                method,band,species,cadence,day,country=item.filename.removesuffix('.csv').split('_')
                key=method,species,day
                if (method not in ('raw','mos') or band!='D0' or cadence!='hourly' or country!='FR'
                        or species not in POINT_SPECIES or day not in days or key in members):
                    raise ValueError('Duplicate or unregistered point data')
                members.add(key)
                cycle=datetime.fromisoformat(day)
                for row in rows:
                    site=row['station_id']; hour=int(row['lead_time_hour']); value=row[f'conc_{method}_micrograms_per_m3']
                    if row['species']!=POINT_SPECIES[species] or not 0<=hour<24 or datetime.fromisoformat(row['datetime'])!=cycle+hour*HOUR:
                        raise ValueError('Point species or forecast clock disagrees')
                    if value and isfinite(float(value)):
                        roster[method,species].add(site)
                        if site in COORDS and hour in steps:
                            case=day,site,species,hour,method
                            if case in result:
                                raise ValueError('Duplicate point forecast')
                            result[case]=float(value)
    for day,site,_,_,_ in result:
        pos=active_position(locations[site],datetime.fromisoformat(day).date())
        la,lo=COORDS[site]
        if not pos or hypot(111195*(float(pos['lat'])-la),111195*cos(radians(la))*(float(pos['lon'])-lo))>150:
            raise ValueError('Point roster alignment exceeds 150 m')
    return result,dict(members=len(members),cycles=len({d for _,_,d in members}),
                       by_species={s:{m:len(roster[m,s]) for m in ('raw','mos')} for s in POINT_SPECIES},
                       confirmed_site_epochs=dict(locations))


def codec():
    sys.path.insert(0,str(codec_root()/'codec'))
    import eccodes
    return eccodes


def field(api,message,key):
    return api.codes_get(message,key)


def clock(api,m):
    keys=('dataDate','dataTime','validityDate','validityTime','step')
    day,hr,vday,vhr,lead=[int(field(api,m,k)) for k in keys]
    start=datetime.strptime(f'{day}{hr:04d}','%Y%m%d%H%M').replace(tzinfo=UTC)
    valid=datetime.strptime(f'{vday}{vhr:04d}','%Y%m%d%H%M').replace(tzinfo=UTC)
    if field(api,m,'dataType')!='fc' or field(api,m,'stepType')!='instant' or start+lead*HOUR!=valid:
        raise ValueError('Invalid archive forecast clock or type')
    return start,lead,valid


def regional_fields(api,path,scope):
    started={datetime.fromisoformat(s.split('/')[0]).replace(tzinfo=UTC) for s in scope['regional']['request']['date']}
    requested_steps=set(map(int,scope['regional']['request']['leadtime_hour']))
    rows=[]
    result={}
    for m in read_messages(api,path):
        start,lead,valid=clock(api,m)
        codes=tuple(field(api,m,k) for k in ('centre','subCentre','discipline','parameterCategory','parameterNumber','level'))
        if codes!=('lfpw',2,0,20,0,0) or start not in started or lead not in requested_steps:
            raise ValueError('Unexpected regional model, clock, or level')
        code=field(api,m,'constituentType')
        name=REGIONAL.get(code,f'constituent_{code}')
        spacing=field(api,m,'iDirectionIncrementInDegrees'),field(api,m,'jDirectionIncrementInDegrees')
        if not np.allclose(spacing,(.1,.1)):
            raise ValueError('Regional grid resolution differs')
        data=api.codes_grib_find_nearest(m,*COORDS['FR03043'])[0]
        value=float(data['value'])*1e9
        case=(start.date().isoformat(),'FR03043',name,lead,'regional_raw')
        if case in result or not isfinite(value):
            raise ValueError('Duplicate or nonfinite regional value')
        result[case]=value
        rows.append(dict(cycle=start.isoformat(),lead_from_initialization=lead,valid_utc=valid.isoformat(),species=name,
                         constituent_type=code,grid_lat=data['lat'],grid_lon=data['lon'],distance_km=data['distance'],
                         source_unit='kg m-3',unit='ug m-3',value=value))
    return result,rows


def column_fields(api,path,scope):
    nominal=datetime.fromisoformat(scope['column']['nominal_issue_utc'])
    boundary=datetime.fromisoformat(scope['column']['target_end_utc'])
    requested=set(map(int,scope['column']['request']['leadtime_hour']))
    rows=[]
    keys=set()
    for m in read_messages(api,path):
        start,lead,valid=clock(api,m)
        short=field(api,m,'shortName')
        species,unit,molar_mass=COLUMNS[short]
        actual=field(api,m,'units')
        if (start!=nominal-12*HOUR or lead not in requested or (short,lead) in keys
                or actual!=unit and not (short=='suaod550' and actual in ('1','dimensionless','Numeric'))):
            raise ValueError('Unexpected column clock, duplicate, lead or physical unit')
        keys.add((short,lead))
        spacing=field(api,m,'iDirectionIncrementInDegrees'),field(api,m,'jDirectionIncrementInDegrees')
        values=api.codes_get_values(m)
        grid=np.column_stack([api.codes_get_array(m,'latitudes'),api.codes_get_array(m,'longitudes')])
        if not np.allclose(spacing,(.4,.4)) or not np.isfinite(values).all() or len(grid)!=len(values):
            raise ValueError('Grid or forecast completeness differs')
        for (lat,lon),value in zip(grid,values,strict=True):
            rows.append(dict(species=species,cycle_utc=start.isoformat(),lead_from_initialization=lead,
                             valid_utc=valid.isoformat(),lead_from_nominal_issue=lead-12,lat=lat,lon=lon,
                             value=value/molar_mass if molar_mass else value,unit='mol m-2' if molar_mass else unit,
                             source_unit=actual,param_id=field(api,m,'paramId')))
    leads={s:sorted(h for k,h in keys if k==s) for s in COLUMNS}
    return rows,dict(fields=len(keys),values=len(rows),leads_by_variable=leads,
                     complete_five_day_geometry=all(set(actual)==requested and max(actual)>=132 for actual in leads.values()),
                     forecast_hours_covered=max(h for _,h in keys)-12,target_hours=(boundary-nominal).total_seconds()/3600,
                     independently_verified_delivery=False,independent_target_reads=0)


def pressure_weather(api,scope,pin):
    details=[]
    values=[]
    for cycle in scope['weather']['cycles']:
        init=datetime.fromisoformat(cycle)
        path=OUT/f'V80_GFS_{init:%Y%m%d%H}.json'
        if not path.exists():
            continue
        report=json.loads(path.read_bytes())
        if report['scope_sha256']!=pin:
            raise ValueError('Weather provenance seal differs')
        changed=report['object'].get('modified')
        detail=dict(cycle=cycle,published_object_timestamp=changed,fields=len(report['fields']),
                    object_timestamp_before_nominal_issue=bool(changed and init<=parsedate_to_datetime(changed)<init+9*HOUR))
        details.append(detail)
        for row in report['fields']:
            message_files=list()
            for grib in read_messages(api,checked_asset(private(),row)):
                start,lead,valid=clock(api,grib)
                nm,expected=GFS[row['parameter']]
                level=int(row['level'].split()[0])
                if (start!=init or lead!=scope['weather']['lead'] or field(api,grib,'shortName')!=nm
                        or field(api,grib,'units')!=expected or field(api,grib,'typeOfLevel')!='isobaricInhPa'
                        or field(api,grib,'level')!=level or field(api,grib,'iDirectionIncrementInDegrees')!=.25):
                    raise ValueError('GFS pressure field identity differs')
                for site,point in scope['weather']['locations'].items():
                    nearest=api.codes_grib_find_nearest(grib,point[0],point[1]%360)[0]
                    message_files.append(dict(site=site,cycle=cycle,valid_utc=valid.isoformat(),field=row['parameter'],
                                              level_hpa=level,unit=expected,latitude=nearest['lat'],longitude=nearest['lon'],
                                              value=nearest['value']))
            if len(message_files)!=len(scope['weather']['locations']):
                raise ValueError('GFS range did not contain exactly one message')
            values.extend(message_files)
    return values,details


def paired(point,obs,steps):
    panels=[]
    for (day,site,species,hour,method),f in point.items():
        if hour not in steps or method not in ('raw','regional_raw'):
            continue
        target=obs.get((site,species),{})
        issue=datetime.fromisoformat(day).replace(tzinfo=UTC)
        y=target.get(issue+hour*HOUR)
        persist=target.get(issue+6*HOUR)
        mos=point.get((day,site,species,hour,'mos')) if method=='raw' else None
        if y is not None and persist is not None and (method!='raw' or mos is not None):
            panels.append(dict(day=day,lead_decision_h=hour-9,lead_initialization_h=hour,site=site,species=species,
                               source='point' if method=='raw' else 'regional_grid',unit='ug m-3',y=y,raw=f,mos=mos,
                               persistence=persist,following_hour_y=target.get(issue+(hour+1)*HOUR)))
    return panels


def describe(panels):
    groups=defaultdict(list)
    for row in panels:
        groups[row['species'],row['source'],row['lead_decision_h']].append(row)
    records=[]
    for (species,source,lead),rows in sorted(groups.items()):
        y=np.asarray([r['y'] for r in rows]); sites=np.asarray([r['site'] for r in rows]); errors={}
        for m in ('raw','mos','persistence'):
            if any(r[m] is None for r in rows):
                continue
            error=np.asarray([r[m] for r in rows])-y
            errors[m]=error
        vy=np.mean((y-y.mean())**2)
        within_y=y.copy()
        for site in set(sites):
            mask=sites==site
            within_y[mask]-=mean(y[mask])
        within_v=np.mean(within_y**2)
        for m,error in errors.items():
            mse=np.mean(error**2)
            within_e=error.copy()
            for site in set(sites):
                mask=sites==site
                within_e[mask]-=mean(error[mask])
            mse_persist=np.mean(errors['persistence']**2)
            records.append(dict(species=species,source=source,lead_h=lead,method=m,pairs=len(rows),
                                sites=len(set(sites)),origins=len({r['day'] for r in rows}),
                                MAE=float(np.mean(np.abs(error))),RMSE=float(np.sqrt(mse)),bias=float(error.mean()),
                                pooled_R2=float(1-mse/vy) if len(rows)>=3 and vy>0 else '',
                                temporal_anomaly_R2=float(1-np.mean(within_e**2)/within_v) if len(rows)>=3 and within_v>0 else '',
                                MSE_skill_vs_persistence=float(1-mse/mse_persist) if mse_persist>0 else '',
                                status='DESCRIPTIVE_SUPPORT_PILOT_NO_INFERENCE'))
    return records


def run():
    scope,pin=sealed_scope(PROTOCOL)
    req=scope['point']['request']
    scheduled={f'{req["year"][0]}-{m}-{d}' for m in req['month'] for d in req['day']}
    api=codec()
    obs,obs_summary=observations(scope,pin,scheduled)
    write_csv(OUT/'V80_STATION_QUALIFICATION.csv',obs_summary)
    report=dict(protocol_sha256=pin,scheduled_surface_dates=len(scheduled),source_occurrences={})
    collected={}
    for name in ('point','regional','column'):
        note,path=receipt(f'V80_ADS_{name.upper()}.json',pin)
        report['source_occurrences'][name]=note['state'] if note else 'PENDING'
        if not path:
            continue
        if name=='point':
            points,report['point']=point_forecasts(path,scheduled,scope['observations']['forecast_steps'])
            collected.update(points)
        elif name=='regional':
            predictors,rows=regional_fields(api,path,scope)
            collected.update(predictors)
            write_csv(OUT/'V80_REGIONAL_FORECAST_FIELDS.csv',rows)
            report['regional']=dict(fields=len(rows),species=sorted({r['species'] for r in rows}),grid_station='FR03043')
        else:
            fields,report['column']=column_fields(api,path,scope)
            write_csv(OUT/'V80_CHENNAI_COLUMN_FIELDS.csv',fields)
    data,report['pressure_weather']=pressure_weather(api,scope,pin)
    if data:
        write_csv(OUT/'V80_GFS_PRESSURE_FIELDS.csv',data)
    panel=paired(collected,obs,scope['observations']['forecast_steps'])
    if panel:
        write_csv(OUT/'V80_MATCHED_PILOT.csv',panel)
        write_csv(OUT/'V80_SURFACE_PILOT_METRICS.csv',describe(panel))
    report.update(matched_rows=len(panel),matched_dates=len({r['day'] for r in panel}),
                  fit_executed=False,promotion_inference=False,operational_model_verification=False)
    atomically(OUT/'V80_SOURCE_QUALIFICATION.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='point'}))


def column_addendum():
    """Qualify a later-arriving pinned column without amending an existing report."""
    scope,pin=sealed_scope(PROTOCOL)
    _,path=receipt('V80_ADS_COLUMN.json',pin)
    conclusion=OUT/'V80_COLUMN_ADDENDUM.json'
    if not path:
        raise ValueError('The pinned column payload has not arrived')
    if conclusion.exists():
        raise FileExistsError('Column addendum already recorded')
    rows,metadata=column_fields(codec(),path,scope)
    output=OUT/'V80_CHENNAI_COLUMN_FIELDS.csv'
    write_csv(output,rows)
    atomically(conclusion,dict(metadata,scope_sha256=pin,payload_sha256=digest(path),
                               decoded_table_sha256=digest(output)))
    print(json.dumps(metadata))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--column-only',action='store_true')
    if parser.parse_args().column_only:
        column_addendum()
    else:
        run()
