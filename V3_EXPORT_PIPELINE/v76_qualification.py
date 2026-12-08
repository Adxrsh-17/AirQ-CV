"""Qualify bounded public-source payloads without scoring or exporting concentrations."""

from collections import Counter, defaultdict
import csv
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from io import TextIOWrapper
import json
from math import isfinite
import re
from time import perf_counter
from zipfile import ZipFile

from .contract import digest
from .v76_ads import OUT, atomically, private, sealed_scope
from .v76_us_probe import grib2_length


QH = timedelta(minutes=15)
HOUR = timedelta(hours=1)
POINT_FILENAME = re.compile(r'(raw|mos)_D([01])_PM25_hourly_(\d{4}-\d{2}-\d{2})_FR\.csv')


def instant(value):
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() != timedelta(0):
        raise ValueError('Observation timestamps must explicitly be UTC')
    return parsed


def checked_asset(directory, proof):
    path = directory / proof['file']
    if path.parent != directory or digest(path) != proof['sha256'] or path.stat().st_size != proof['bytes']:
        raise ValueError('Payload does not match its saved receipt')
    return path


def scan_point(path, cycle_dates):
    forecast = defaultdict(dict)
    position = defaultdict(list)
    counts = []
    with ZipFile(path) as archive:
        members = archive.infolist()
        if len(members) != 2 * len(cycle_dates) * 2 + 1 or sum(m.file_size for m in members) > 8_000_000:
            raise ValueError('Unexpected station archive inventory')
        if len({m.filename for m in members}) != len(members):
            raise ValueError('Duplicate station archive member')
        for item in members:
            match = POINT_FILENAME.fullmatch(item.filename)
            with archive.open(item) as stream:
                rows = csv.DictReader(TextIOWrapper(stream, encoding='utf-8-sig'), delimiter=';')
                if not match:
                    if not re.fullmatch(r'station_list_\d{8}\.csv', item.filename) or position:
                        raise ValueError('Unexpected archive member')
                    for row in rows:
                        position[row['id']].append(row)
                    continue
                method, band, cycle = match.groups()
                if cycle not in cycle_dates:
                    raise ValueError('Unexpected forecast cycle')
                start = datetime.fromisoformat(cycle).replace(tzinfo=UTC)
                expected = set(range(int(band) * 24, (int(band) + 1) * 24))
                col = f'conc_{method}_micrograms_per_m3'
                roster = defaultdict(set)
                numeric = 0
                for row in rows:
                    lead = int(row['lead_time_hour'])
                    local_clock = datetime.fromisoformat(row['datetime'])
                    if local_clock.tzinfo is not None:
                        raise ValueError('Unexpected forecast clock format')
                    valid = local_clock.replace(tzinfo=UTC)
                    station = row['station_id']
                    key = (cycle, station, lead)
                    if (row['species'] != 'PM2.5' or not re.fullmatch(r'FR\d{5}', station)
                            or lead not in expected or valid != start + lead * HOUR or key in forecast[method]):
                        raise ValueError('Forecast PM2.5 identity, clock or key differs')
                    value = row[col]
                    usable = bool(value) and isfinite(float(value))
                    forecast[method][key] = usable
                    numeric += usable
                    roster[station].add(lead)
                if not roster or any(leads != expected for leads in roster.values()):
                    raise ValueError('Partial or empty lead band')
                counts.append(dict(file=item.filename, cycle=cycle, member=method, band=band,
                                   rows=sum(map(len, roster.values())), finite_rows=numeric,
                                   sites=len(roster), bytes_compressed=item.compress_size))
    if not position or len(counts) != 4 * len(cycle_dates):
        raise ValueError('Required forecast members or station metadata missing')
    return forecast, position, counts


def active_position(positions, valid_date):
    matches = [row for row in positions if date.fromisoformat(row['date_start']) <= valid_date
               and (not row['date_end'] or date.fromisoformat(row['date_end']) >= valid_date)]
    if len(matches) > 1:
        raise ValueError('Ambiguous effective site coordinates')
    return matches[0] if matches else None


def supported_quarters(rows, stations, start, end):
    found = defaultdict(dict)
    tally = defaultdict(Counter)
    seen = set()
    for row in rows:
        station = row['id_station']
        ts = instant(row['date_debut'])
        identity = (station, ts)
        if (station not in stations or row['polluant_id'] != '39' or not row['label_polluant'].endswith('(PM2.5)')
                or row['unite'] != 'µg-m3' or row['temporalite'] != 'quart-horaire'
                or not start <= ts <= end or (ts-start) % QH or identity in seen):
            raise ValueError('Observation source, unit, timestamp or unique key differs')
        seen.add(identity)
        tally[station]['records'] += 1
        if row['validation'] != 'validée' or not row['valeur']:
            tally[station]['unvalidated_or_empty'] += 1
            continue
        value = float(row['valeur'])
        if not isfinite(value):
            tally[station]['nonfinite'] += 1
            continue
        found[station][ts] = value
        tally[station]['validated'] += 1
        tally[station]['negative_validated'] += value < 0
    return found, tally


def hourly_mean(quarter, hour_end):
    starts = [hour_end - q * QH for q in range(4, 0, -1)]
    if all(ts in quarter for ts in starts):
        return sum(quarter[ts] for ts in starts) / 4
    return None


def paired_leads(forecast, cycle, station):
    raw, mos = forecast['raw'], forecast['mos']
    return {h for h in range(48) if raw.get((cycle, station, h)) and mos.get((cycle, station, h))}


def one_hour_mean_interval(message, initialization):
    """Read GRIB2 PDT 4.8 directly rather than treating GDAL's step as the end."""
    if grib2_length(message[:16]) != len(message) or message[-4:] != b'7777':
        raise ValueError('Message boundary differs')
    offset = 16
    while offset < len(message) - 4:
        length = int.from_bytes(message[offset:offset+4],'big')
        if length < 5 or offset + length > len(message)-4:
            raise ValueError('Invalid GRIB2 section length')
        section = message[offset:offset+length]
        if section[4] == 4:
            if (length != 58 or int.from_bytes(section[7:9],'big') != 8 or section[41] != 1
                    or section[46] != 0 or section[17] != 1 or section[48] != 1
                    or int.from_bytes(section[49:53],'big') != 1):
                raise ValueError('Expected one hourly mean in NOAA GRIB2 PDT 4.8')
            start = initialization + HOUR * int.from_bytes(section[18:22],'big')
            end = datetime(int.from_bytes(section[34:36],'big'),*section[36:41],tzinfo=UTC)
            if end != start + HOUR:
                raise ValueError('GRIB2 interval clocks disagree')
            return start, end
        offset += length
    raise ValueError('Missing GRIB2 product definition')


def regional_field(tags):
    """Identify CAMS regional GRIB2 via centre and composition-specific PDT 4.40."""
    codes = {'40009':'particulate_matter_2.5um','62006':'pm2.5_sulphate','5':'nitrogen_dioxide'}
    pd = tags['GRIB_PDS_TEMPLATE_ASSEMBLED_VALUES'].split()
    identity = tags['GRIB_IDS']
    if (tags['GRIB_PDS_PDTN'] != '40' or pd[:2] != ['20','0'] or pd[2] not in codes
            or pd[3] != '2' or tags['GRIB_SHORT_NAME'] != '0-SFC' or tags['GRIB_UNIT'] != '[kg/(m^3)]'
            or not re.match(r'^CENTER=85\([^)]*\) SUBCENTER=2\b',identity)
            or 'TYPE=1(Forecast)' not in identity):
        raise ValueError('Unexpected regional forecast product, species or units')
    return codes[pd[2]]


def regional_qualification(path, scope):
    import numpy as np
    import rasterio

    request = scope['request']
    initialization = datetime.fromisoformat(request['date'][0].split('/')[0]+'T'+request['time'][0]).replace(tzinfo=UTC)
    expected = {(field,int(lead)) for field in request['variable'] for lead in request['leadtime_hour']}
    seen, bands = set(), []
    with rasterio.open(path) as grid:
        if not grid.crs.is_geographic or grid.transform.a <= 0 or grid.transform.e >= 0:
            raise ValueError('Regional grid must be geographic and north-up')
        west, south, east, north = grid.bounds
        if not np.allclose((north,west,south,east),request['area']):
            raise ValueError('Regional crop footprint differs')
        for index in grid.indexes:
            tags = grid.tags(index)
            variable = regional_field(tags)
            init = datetime.fromtimestamp(int(tags['GRIB_REF_TIME']), UTC)
            valid = datetime.fromtimestamp(int(tags['GRIB_VALID_TIME']), UTC)
            lead, seconds = divmod(int(tags['GRIB_FORECAST_SECONDS']),3600)
            key = (variable,lead)
            if init != initialization or seconds or valid != init+HOUR*lead or key not in expected or key in seen:
                raise ValueError('Regional chemistry forecast time or inventory differs')
            values = grid.read(index,masked=True).compressed()
            finite = values[np.isfinite(values)]
            bands.append(dict(variable=variable,lead_hour=lead,valid_time_utc=valid.isoformat(),
                              finite_unmasked_cells=int(finite.size),
                              unavailable_cells=int(grid.height*grid.width-finite.size),
                              production_status=re.search(r'PROD_STATUS=(\d+)',tags['GRIB_IDS']).group(1)))
            seen.add(key)
        if seen != expected:
            raise ValueError('Regional forecast lead or variable missing')
        return dict(init_utc=initialization.isoformat(),model='ensemble_median',shape=[grid.height,grid.width],
                    resolution_degrees=list(grid.res),bounds_wsen_deg=list(grid.bounds),unit='kg m-3',
                    convert_to_micrograms_per_m3=1_000_000_000,fields=bands,
                    historical_operation_proven=False)


def qualification():
    started = perf_counter()
    p = private()
    point, point_pin = sealed_scope(OUT/'V76_POINT_SCOPE.json')
    atmo, atmo_pin = sealed_scope(OUT/'V76_ATMOSUD_SUPPLEMENT_SCOPE.json')
    receipt = json.loads((OUT/'V76_POINT_ACQUISITION.json').read_bytes())
    if receipt['scope_sha256'] != point_pin:
        raise ValueError('Wrong point request')
    cycles = ['-'.join((point['request']['year'][0], point['request']['month'][0], day))
              for day in point['request']['day']]
    point_path = checked_asset(p, dict(receipt, file='POINT.zip'))
    forecasts, positions, fields = scan_point(point_path, cycles)
    primary = point['station_qualification_roster']
    for method in forecasts.values():
        if any(key[1] in primary for key in method):
            raise ValueError('Primary roster finding differs and needs review')
    all_sites = {key[1] for key in forecasts['raw']}
    stations = set(atmo['stations'])
    overlap = {s for s in all_sites if s.startswith('FR03')
               and all(paired_leads(forecasts, cycle, s) == set(range(48)) for cycle in cycles)}
    if overlap != stations:
        raise ValueError('Supplementary support-only selection differs')
    atmo_receipt = json.loads((OUT/'V76_ATMOSUD_ACQUISITION.json').read_bytes())
    if atmo_receipt['scope_sha256'] != atmo_pin or len(atmo_receipt['items']) != 1 + len(cycles):
        raise ValueError('Wrong observation request')
    files = [checked_asset(p, item) for item in atmo_receipt['items']]
    station_info = {r['id_station']: r for r in json.loads(files[0].read_bytes())['stations']}
    support = []
    for cycle, clock, path in zip(cycles, atmo['periods'], files[1:], strict=True):
        origin = datetime.fromisoformat(cycle).replace(tzinfo=UTC)
        start, end = map(instant, clock)
        with path.open(encoding='utf-8-sig', newline='') as stream:
            valid, totals = supported_quarters(csv.DictReader(stream, delimiter=';'), stations, start, end)
        for station in sorted(stations):
            row = station_info[station]
            channel = row['variables']['39']
            if (channel['label'] != 'PM2.5' or instant(channel['date_debut']) > start
                    or (channel['date_fin'] and instant(channel['date_fin']) < end)):
                raise ValueError('Effective observation PM2.5 identity differs')
            paired = paired_leads(forecasts, cycle, station)
            complete = {h for h in paired if hourly_mean(valid[station], origin + h * HOUR) is not None}
            offset = 0.
            for lead in paired:
                hour_end = origin + lead * HOUR
                site = active_position(positions[station], hour_end.date())
                if not site:
                    raise ValueError('Missing effective station position')
                offset = max(offset, abs(float(site['lon']) - row['longitude']),
                             abs(float(site['lat']) - row['latitude']))
            if offset > 0.0001:
                raise ValueError('Observation and forecast site coordinates differ')
            issue = int(point['nominal_issue_floor_utc'].split(':')[0])
            support.append(dict(cycle_utc=cycle, station=station, site_name=row['nom_station'],
                                status='SUPPLEMENTARY_RETROSPECTIVE_SUPPORT', latitude=row['latitude'],
                                longitude=row['longitude'], coordinate_difference_max_deg=offset,
                                channel_effective_utc=channel['date_debut'],
                                expected_quarter_slots=int((end-start)/QH)+1,
                                returned_quarters=totals[station]['records'],
                                validated_quarters=totals[station]['validated'],
                                negative_validated_quarters=totals[station]['negative_validated'],
                                paired_raw_mos_forecast_hours=len(paired), complete_matched_hours=len(complete),
                                matched_hours_wholly_at_or_after_09z=sum(h > issue for h in complete),
                                plus1_supported=int(issue+1 in complete), plus3_supported=int(issue+3 in complete),
                                plus6_supported=int(issue+6 in complete)))
        for station in primary:
            support.append(dict(cycle_utc=cycle, station=station, status='FAIL_NO_PM25_ROSTER',
                                paired_raw_mos_forecast_hours=0, complete_matched_hours=0,
                                matched_hours_wholly_at_or_after_09z=0, plus1_supported=0,
                                plus3_supported=0, plus6_supported=0))
    seen = {field:sum(row.get(field,0) for row in support) for field in (
        'expected_quarter_slots', 'returned_quarters', 'validated_quarters', 'negative_validated_quarters',
        'complete_matched_hours', 'matched_hours_wholly_at_or_after_09z',
        'plus1_supported', 'plus3_supported', 'plus6_supported')}
    loss = len(forecasts['raw'].keys() ^ forecasts['mos'].keys())
    result = dict(raw_rows=len(forecasts['raw']), mos_rows=len(forecasts['mos']), raw_mos_key_mismatches=loss,
                  finite_pairs=sum(forecasts['raw'][k] and forecasts['mos'].get(k,False) for k in forecasts['raw']),
                  france_unique_sites=len(all_sites), supplemental_sites=sorted(stations), primary_sites=primary,
                  actual_historical_delivery_proven=False, provider_method_bound_to_station_epoch=False,
                  precursor_forecast_metadata_members=fields, **seen,
                  point_bytes=receipt['bytes'], observation_bytes=atmo_receipt['total_bytes'],
                  station_support_seconds=perf_counter()-started)
    return result, support


def us_qualification():
    import numpy as np
    import rasterio

    root = private()
    audit = json.loads((OUT/'V76_US_PROBE.json').read_bytes())
    scope, pin = sealed_scope(OUT/'V76_US_SCOPE.json')
    if audit['scope_sha256'] != pin:
        raise ValueError('Wrong US scope')
    path = checked_asset(root, audit['naqfc'])
    with rasterio.open(path) as field:
        tags = field.tags(1)
        package = {key:tags[key] for key in (
            'GRIB_ELEMENT', 'GRIB_UNIT', 'GRIB_SHORT_NAME','GRIB_PDS_PDTN','GRIB_PDS_TEMPLATE_NUMBERS',
            'GRIB_PDS_TEMPLATE_ASSEMBLED_VALUES','GRIB_IDS','GRIB_FORECAST_SECONDS') if key in tags}
        if 'TYPE=1(Forecast)' not in tags['GRIB_IDS'] or tags['GRIB_ELEMENT']!='PMTF' or field.count != 1:
            raise ValueError('Expected an operational fine-particle forecast message')
        init = datetime.fromtimestamp(int(tags['GRIB_REF_TIME']),UTC)
        valid = datetime.fromtimestamp(int(tags['GRIB_VALID_TIME']),UTC)
        start, end = one_hour_mean_interval(path.read_bytes(),init)
        if end != valid:
            raise ValueError('GRIB2 valid time differs from hourly mean endpoint')
        package.update(init_utc=init.isoformat(), valid_utc=valid.isoformat(), shape=[field.height,field.width],
                       measurement_window_start_utc=start.isoformat(),measurement_window_end_utc=end.isoformat(),
                       resolution_m=list(field.res), crs_name=field.crs.to_dict().get('proj'),
                       finite_unmasked_cells=int(np.isfinite(field.read(1,masked=True).compressed()).sum()))
    stamp = parsedate_to_datetime(audit['naqfc']['last_modified'])
    path = checked_asset(root,audit['airnow'])
    expected = datetime.strptime(scope['observation_object'].rsplit('/',1)[-1].split('_')[1].split('.')[0],
                                 '%Y%m%d%H').replace(tzinfo=UTC)
    stats = Counter()
    aqs_ids = set()
    with path.open(encoding='utf-8-sig',errors='strict',newline='') as stream:
        for row in csv.DictReader(stream):
            stats['rows'] += 1
            if row['CountryCode'] != 'US' or not row['PM25']:
                continue
            date_pattern = '%m/%d/%Y' if len(row['ValidDate'].rsplit('/',1)[-1]) == 4 else '%m/%d/%y'
            timestamp = datetime.strptime(row['ValidDate']+' '+row['ValidTime'],date_pattern+' %H:%M').replace(tzinfo=UTC)
            if timestamp != expected or not isfinite(float(row['PM25'])) or row['PM25_Unit'] != 'UG/M3':
                raise ValueError('Unexpected US observation clock, value or unit')
            stats['numerical_us_pm25'] += 1
            stats['negative_us_pm25'] += float(row['PM25']) < 0
            aqs_ids.add(row['AQSID'])
    return dict(naqfc=package, archive_object_after_sample_valid_time=stamp>valid,
                archive_object_last_modified_utc=stamp.isoformat(), historical_original_release_proven=False,
                airnow=dict(**stats,measurement_start_utc=expected.isoformat(),unique_us_pm25_site_ids=len(aqs_ids),
                            measurement_end_utc=(expected+HOUR).isoformat(),final_regulatory_targets=False),
                forecast_and_measurement_windows_match=start==expected and end==expected+HOUR,
                aqs=audit['aqs'])


def write_support(rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    path = OUT/'V76_STATION_SUPPORT.csv'
    part = path.with_suffix('.csv.part')
    with part.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    part.replace(path)


if __name__ == '__main__':
    france, rows = qualification()
    us = us_qualification()
    write_support(rows)
    atomically(OUT/'V76_PAYLOAD_QUALIFICATION.json',dict(france=france,us=us,model_fitting_or_scoring=False))
    print(json.dumps({'matches':france['complete_matched_hours'],'us_pm25':us['airnow']['numerical_us_pm25']}))
