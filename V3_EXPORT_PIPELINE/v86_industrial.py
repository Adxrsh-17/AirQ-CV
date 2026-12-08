"""Audit clock-aligned source and receptor support without fitting or forecast scoring."""

from collections import defaultdict
import csv
from datetime import UTC, datetime, timedelta, timezone
import io
from math import isfinite
from zoneinfo import ZoneInfo

import numpy as np
from pyproj import Geod

from .v76_ads import atomically, sealed_scope
from .v76_qualification import checked_asset
from .v78_roster import write_csv
from .v85_acquire import OUT as V85, private as previous_private
from .v86_acquire import OUT, load, private

HOUR = timedelta(hours=1)
GEOD = Geod(ellps='WGS84')


def payload(name, prior=False, decode=True):
    root, cache, tag = (V85, previous_private(), 'V85') if prior else (OUT, private(), 'V86')
    path = root/f'{tag}_{name.upper()}_RECEIPT.json'
    if not path.exists():
        return None
    receipt = load(path)
    if receipt['code'] != 200 or 'file' not in receipt:
        return None
    source = checked_asset(cache, receipt)
    return load(source) if decode else source.read_text('utf-8-sig')


def standard_clock(day, hour, spec):
    local = datetime.fromisoformat(day).replace(hour=hour, tzinfo=ZoneInfo(spec['zone']))
    standard = local.utcoffset()-local.dst()
    if standard != timedelta(hours=spec['offset_hours']):
        raise ValueError('Facility standard clock differs from the fixed offset')
    return local.replace(tzinfo=timezone(standard)).astimezone(UTC)


def angle(a, b):
    return abs((a-b+180) % 360-180)


def geometry(start, stop):
    lat, lon = start
    y, x = stop
    bearing, _, d = GEOD.inv(lon, lat, x, y)
    return d/1000, bearing % 360


def qwind(value):
    direction, dqc, _, speed, sqc = value.split(',')
    if dqc in ('0','1','4','5') and sqc in ('0','1','4','5') and int(direction)<=360 and 10<=int(speed)<9999:
        return float(direction)%360, int(speed)/10
    return None


def station_rows(packet, station, spec):
    methods = defaultdict(dict)
    for row in packet:
        ident = row['state_code']+row['county_code']+row['site_number']
        if row['parameter_code'] != '42401':
            continue
        if ident != station:
            raise ValueError('AQS response includes a different station')
        value = row['sample_measurement']
        if row['sample_duration'] != '1 HOUR' or row['units_of_measure_code'] != '008' or row['method_type'] not in ('FRM','FEM'):
            continue
        local = datetime.fromisoformat(row['date_local']+'T'+row['time_local'])
        utc = datetime.fromisoformat(row['date_gmt']+'T'+row['time_gmt']).replace(tzinfo=UTC)
        if local.minute != 0 or utc != standard_clock(local.date().isoformat(),local.hour,spec):
            raise ValueError('AQS paired clock mismatches standard-time mapping')
        key = int(row['poc']), row['method_code']
        if utc in methods[key]:
            raise ValueError('Duplicate timestamp on a single AQS instrument')
        reported = value if value is not None and isfinite(value) else None
        methods[key][utc] = dict(value=reported if not row['qualifier'] else None, reported=reported,
                                 mdl=row['detection_limit'], coords=(row['latitude'],row['longitude']),
                                 local_day=row['date_local'],flag=row['qualifier'])
    return methods


def measured_total(rows, spec):
    series = defaultdict(dict)
    for row in rows:
        if int(row['facilityId']) != spec['oris']:
            raise ValueError('CEMS response includes a different facility')
        when = standard_clock(row['date'],row['hour'],spec)
        unit = row['unitId']
        if unit in series[when]:
            raise ValueError('Duplicate unit and CEMS hour')
        series[when][unit] = row
    totals = {}
    for when, units in series.items():
        if set(units) != set(spec['expected_units']):
            continue
        masses = [0.0 if u['opTime'] == 0 and u['so2Mass'] in (None,0) else
                  float(u['so2Mass']) if u['opTime'] == 1 and u['so2MassMeasureFlg'] == 'Measured' and u['so2Mass'] is not None
                  else None for u in units.values()]
        if all(m is not None and isfinite(m) and m >= 0 for m in masses):
            totals[when] = sum(masses)
    return totals


def winds(text, ident):
    weather = defaultdict(list)
    coords = set()
    for row in csv.DictReader(io.StringIO(text or '')):
        if row['STATION'] != ident:
            raise ValueError('NOAA response includes a different airport')
        coords.add((float(row['LATITUDE']),float(row['LONGITUDE'])))
        q = qwind(row['WND']) if row['WND'] else None
        if q is not None:
            stamp = datetime.fromisoformat(row['DATE']).replace(tzinfo=UTC)
            hour = stamp.replace(minute=0,second=0,microsecond=0)
            weather[hour].append((abs(stamp-hour-HOUR/2),stamp,q))
    if len(coords) > 1:
        raise ValueError('Observed airport coordinates differ')
    return {hour:min(values)[2] for hour,values in weather.items()}, next(iter(coords),None)


def read_aqs(label, month):
    return (payload(f'aqs_{label}_{month}',prior=month in ('02','07')) or {}).get('Data', [])


def read_cems(cluster, month):
    if month == '07':
        name = 'epa_martin_emissions' if cluster == 'martin' else 'mill_emissions'
        return (payload(name,prior=True) or {}).get('items',[])
    if cluster == 'mill' and month in ('04','10'):
        return [r for p in (1,2) for r in (payload(f'cems_mill_{month}_page{p}') or {}).get('items',[])]
    return (payload(f'cems_{cluster}_{month}') or {}).get('items',[])


def stack_audit():
    outputs = []
    roster = [row for source in ('epa_configurations','mill_configurations') for row in
              (payload(source,prior=source=='epa_configurations') or {}).get('items',[]) if row['orisCode'] in (6146,1364)]
    previous_id = load(V85/'V85_STACK_QUALIFICATION.json')['6146']['config_id']
    for config in roster:
        ident, oris = config['id'],config['orisCode']
        dataset = payload(f'epa_plan_{oris}',prior=True) if ident == previous_id else payload(f'stack_{ident}')
        if not dataset:
            continue
        for loc in dataset['monitoringLocationData']:
            attrs = loc['monitoringLocationAttribData']
            rel = loc.get('unitId') or loc.get('stackPipeId')
            for a in attrs:
                outputs.append(dict(oris=oris,config=ident,location=rel,
                                    begin=a['beginDate'],end=a['endDate'],height_ft=a.get('stackHeight'),
                                    area_sq_ft=a.get('crossAreaStackExit'),ground_ft=a.get('groundElevation'),
                                    so2_methods=';'.join(m['monitoringMethodCode'] for m in loc['monitoringMethodData']
                                                        if m['parameterCode']=='SO2'),
                                    stack_relationships=len(dataset['unitStackConfigurationData'])))
    return outputs


def support():
    scope,_ = sealed_scope(OUT/'V86_INDUSTRIAL_SCOPE.json')
    detail, summary, support_rows = [], {}, []
    windows = sorted(scope['cached_local_windows']+scope['new_local_windows'])
    for cluster,spec in scope['clusters'].items():
        spec['expected_units'] = ('1','2','3') if cluster == 'martin' else ('1','2','3','4')
        ident = '72247003901' if cluster == 'martin' else spec['airport']
        w, airport_coords = winds(payload('wind_martin_corrected' if cluster=='martin' else 'wind_mill',decode=False),ident)
        station = {}
        for label, site in spec['stations'].items():
            packets = [r for lo,_ in windows for r in read_aqs(label,lo[5:7])]
            methods = station_rows(packets,site,spec)
            if not methods:
                continue
            key = min(methods)
            chosen = methods[key]
            coords = {r['coords'] for r in chosen.values()}
            if len(coords) != 1:
                raise ValueError('Receptor moved during the fixed sample')
            d,b = geometry(spec['coords'],next(iter(coords)))
            station[label] = (d,b,chosen)
            for lo, hi in windows:
                observations = [r for r in chosen.values() if lo<=r['local_day']<=hi]
                finite = [r for r in observations if r['value'] is not None]
                support_rows.append(dict(cluster=cluster,station=label,station_id=site,poc=key[0],method=key[1],
                                    instrument_count=len(methods),window_start=lo,window_end=hi,distance_km=d,
                                    bearing_deg=b,reported_hour_rows=len(observations),finite_unflagged_hours=len(finite),
                                    finite_reported_hours=sum(r['reported'] is not None for r in observations),
                                    finite_qapp_issue_hours=sum(r['reported'] is not None and
                                            '6 - QAPP Issue.' in (r['flag'] or '') for r in observations),
                                    low_hours=sum(r['mdl'] is not None and r['value']<r['mdl'] for r in finite),
                                    negative=sum(r['value']<0 for r in finite),zero=sum(r['value']==0 for r in finite)))
        cems = [r for lo,_ in windows for r in read_cems(cluster,lo[5:7])]
        mass = measured_total(cems,spec)
        for label, (distance,bearing,obs) in station.items():
            if distance>25:
                continue
            candidate_bgs = {k:(d,b,values) for k,(d,b,values) in station.items() if k!=label}
            for t,r in sorted(obs.items()):
                if r['value'] is None or t not in w:
                    continue
                direction,speed = w[t]
                down = angle(bearing,direction+180)<=45
                delay = distance / (3.6*speed)
                release = t - int(delay+.5)*HOUR
                transmitted = down and release in mass and release in w and angle(bearing,w[release][0]+180)<=45
                backgrounds = [name for name,(d,b,values) in candidate_bgs.items() if d<=40 and
                               angle(b,direction)<=45 and t in values and values[t]['value'] is not None]
                detail.append(dict(cluster=cluster,station=label,start_utc=t.isoformat(),local_day=r['local_day'],
                                   ppb=r['value'],below_mdl=r['mdl'] is not None and r['value']<r['mdl'],
                                   wind_from_deg=direction,wind_speed_m_s=speed,travel_hours=delay,
                                   downwind_surface_proxy=down,matched_observed_emissions=transmitted,
                                   observed_cems_lbs=mass[release] if transmitted else None,
                                   geometrically_upwind_monitors=';'.join(backgrounds),
                                   dynamic_upwind_candidate=bool(down and backgrounds)))
        panel = [r for r in detail if r['cluster']==cluster]
        hits = [r for r in panel if r['matched_observed_emissions']]
        bg = [r for r in hits if r['dynamic_upwind_candidate']]
        summary[cluster] = dict(airport=ident,airport_distance_km=geometry(spec['coords'],airport_coords)[0] if airport_coords else None,
                                source_offset_hours=spec['offset_hours'],cems_unit_hours=len(cems),
                                fully_measured_or_confirmed_off_facility_hours=len(mass),wind_paired_receptor_hours=len(panel),
                                wind_paired_days=len({r['local_day'] for r in panel}),
                                downwind_hours=sum(r['downwind_surface_proxy'] for r in panel),
                                emission_transport_pairs=len(hits),emission_transport_days=len({r['local_day'] for r in hits}),
                                above_or_at_mdl_emission_pairs=sum(not r['below_mdl'] for r in hits),
                                geometric_upwind_triplets=len(bg),geometric_upwind_triplet_days=len({r['local_day'] for r in bg}),
                                downwind_median_ppb=float(np.median([r['ppb'] for r in panel if r['downwind_surface_proxy']])) if hits else None,
                                off_wind_median_ppb=float(np.median([r['ppb'] for r in panel if not r['downwind_surface_proxy']])) if hits else None,
                                eligible_forecast_support=False)
    stack_rows = stack_audit()
    write_csv(OUT/'V86_STACK_SUPPORT.csv',stack_rows)
    write_csv(OUT/'V86_RECEPTOR_SEASON_SUPPORT.csv',support_rows)
    write_csv(OUT/'V86_OBSERVED_TRANSPORT_SUPPORT.csv',detail)
    atomically(OUT/'V86_INDUSTRIAL_QUALIFICATION.json',dict(by_cluster=summary,stack_rows=len(stack_rows),
        evidence_tier='RETROSPECTIVE_SURFACE_TRANSPORT_SUPPORT_ONLY',causal_delivery_verified=False,
        modeled_transport_verified=False,co_source_independent_background_verified=False,fitted_models=0,scored_cases=0))
    return summary


if __name__ == '__main__':
    print(support())
