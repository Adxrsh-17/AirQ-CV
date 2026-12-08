"""Resumable public-data qualification for the two V8.6 studies."""

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import quote, urlencode, urlsplit
from xml.etree import ElementTree

import requests

from .contract import ROOT
from .v76_ads import atomically, sealed_scope
from .v76_qualification import checked_asset
from .v80_acquire import Budget, retain, send
from .v85_acquire import OUT as V85, aqs, http, private as previous_private
from .v85_l2 import GROUPS, MEEO, RangeReader, clean, numeric, read_scene, reuse_ranges

OUT = ROOT / 'experiments/AIRQ_ASTRA_V8_6_QUALIFICATION_20261207'
HOSTS = {'aqs.epa.gov', 'api.epa.gov', 'www.ncei.noaa.gov', 'meeo-s5p.s3.eu-central-1.amazonaws.com'}
PRODUCT = {'SO2': 'L2__SO2___', 'NO2': 'L2__NO2___', 'CO': 'L2__CO____'}


def load(path):
    return json.loads(path.read_bytes())


def private():
    path = Path(os.environ['LOCALAPPDATA']) / 'AirQAstra/V8-6-Private'
    path.mkdir(parents=True, exist_ok=True)
    if path.resolve() != path or 'onedrive' in str(path).casefold() or path.is_relative_to(ROOT):
        raise ValueError('Private unsynced storage is required')
    return path


class Acquisition:
    def __init__(self, name):
        self.name = name
        self.scope, pin = sealed_scope(OUT / f'V86_{name.upper()}_SCOPE.json')
        self.store = private()
        self.budget = Budget(self.store / f'{name}.sqlite3', self.scope, pin)
        self.session = http()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.session.close()
        atomically(OUT / f'V86_{self.name.upper()}_LEDGER.json', self.budget.records())

    def call(self, key, url, cap, method='GET', headers=None):
        uri = urlsplit(url)
        if uri.scheme != 'https' or uri.hostname not in HOSTS or uri.username or uri.password:
            raise ValueError('Unregistered source authority')
        path = OUT / f'V86_{key.upper()}_RECEIPT.json'
        if path.exists():
            receipt = load(path)
            if (receipt['scope_sha256'], receipt['url'], receipt['method']) != (self.budget.pin, url, method):
                raise ValueError('Cache metadata changed')
            return receipt, checked_asset(self.store, receipt).read_bytes() if 'file' in receipt else b''
        history = self.budget.records()
        room = self.scope['max_received_bytes'] - sum(row['bytes'] or 0 for row in history)
        age = (datetime.now(UTC) - datetime.fromisoformat(history[0]['start'])).total_seconds() if history else 0
        if (any(row['end'] is None or row['purpose'] == key for row in history)
                or room <= 1 or len(history) >= self.budget.total or age+52 >= self.scope['max_wall_seconds']):
            raise ValueError('Stage budget or interrupted request blocks another transfer')
        headers = dict(headers or {})
        if uri.hostname == 'api.epa.gov':
            headers['x-api-key'] = os.environ.get('EPA_CAM_API_KEY') or os.environ.get('EPA_API_KEY') or 'DEMO_KEY'
        try:
            receipt, body = send(self.session, self.budget, 'public', method, url, key, min(cap, room-1), headers)
        except (ValueError, OSError, requests.RequestException) as exc:
            row = self.budget.records()[-1]
            receipt, body = dict(code=row['status'], bytes=row['bytes'], error=type(exc).__name__), b''
        if body:
            receipt = retain(body, self.store / f'{key}.payload', receipt)
        receipt.update(url=url, method=method, scope_sha256=self.budget.pin)
        atomically(path, receipt)
        return receipt, body


def industrial():
    api = 'https://api.epa.gov/easey/'
    with Acquisition('industrial') as a:
        scope = a.scope
        reads = []
        for cluster, spec in scope['clusters'].items():
            windows = scope['new_local_windows']
            for lo, hi in windows:
                for label, station in spec['stations'].items():
                    url = aqs('https://aqs.epa.gov/data/api', 'sampleData', station, '42401',
                              datetime.fromisoformat(lo), datetime.fromisoformat(hi))
                    reads.append((f'aqs_{label}_{lo[5:7]}', url, 250000))
            for lo, hi in [scope['cached_local_windows'][0], *windows]:
                inputs = urlencode(dict(facilityId=spec['oris'], beginDate=lo, endDate=hi, page=1, perPage=500))
                reads.append((f'cems_{cluster}_{lo[5:7]}', api+'emissions-mgmt/emissions/apportioned/hourly?'+inputs, 430000))
            weather = 'https://www.ncei.noaa.gov/access/services/data/v1?'+urlencode(dict(
                dataset='global-hourly', stations=spec['airport'], startDate='2024-02-04', endDate='2024-10-13',
                dataTypes='WND', format='csv', includeStationName='true', includeStationLocation='true'))
            reads.append((f'wind_{cluster}', weather, 2500000))
        for key, url, cap in reads:
            a.call(key, url, cap)
        raw = a.call('mill_configurations', api+'monitor-plan-mgmt/configurations?orisCodes=1364', 250000)[1]
        old = load(V85/'V85_EPA_CONFIGURATIONS_RECEIPT.json')
        from .v85_stacks import plans
        martin = load(checked_asset(previous_private(), old))['items']
        configs = martin + (json.loads(raw).get('items', []) if raw else [])
        for quarter in (1, 2, 3, 4):
            eligible, _ = plans(configs, (2024, quarter))
            for code in (1364, 6146):
                for row in eligible.get(code, []):
                    ident = row['id']
                    if not re.fullmatch(r'MDC-[A-Fa-f0-9]+', ident):
                        raise ValueError('Monitor plan identity has unexpected form')
                    if code == 6146 and ident == load(V85/'V85_STACK_QUALIFICATION.json')['6146']['config_id']:
                        continue
                    a.call('plan_'+ident, api+'monitor-plan-mgmt/plans/export?'+urlencode(
                        dict(planId=ident, reportedValuesOnly='true')), 450000)
    return len(a.budget.records())


def industrial_recovery():
    with Acquisition('industrial_recovery') as a:
        scope = a.scope
        weather = 'https://www.ncei.noaa.gov/access/services/data/v1?'+urlencode(dict(
            dataset='global-hourly', stations=scope['longview_station'], startDate='2024-02-04', endDate='2024-10-13',
            dataTypes='WND', format='csv', includeStationName='true', includeStationLocation='true'))
        a.call('wind_martin_corrected', weather, 2900000)
        for lo, hi in scope['mill_local_windows']:
            for page in (1, 2):
                query = urlencode(dict(facilityId=1364, beginDate=lo, endDate=hi, page=page, perPage=240))
                a.call(f'cems_mill_{lo[5:7]}_page{page}',
                       'https://api.epa.gov/easey/emissions-mgmt/emissions/apportioned/hourly?'+query, 510000)
    return len(a.budget.records())


def stack_recovery():
    from .v85_stacks import plans
    with Acquisition('stack') as a:
        old = load(V85/'V85_EPA_CONFIGURATIONS_RECEIPT.json')
        mill = load(OUT/'V86_MILL_CONFIGURATIONS_RECEIPT.json')
        cfg = load(checked_asset(previous_private(), old))['items'] + load(checked_asset(a.store, mill))['items']
        prior = load(V85/'V85_STACK_QUALIFICATION.json')['6146']['config_id']
        admitted = {row['id'] for q in range(1, 5) for fac, rows in plans(cfg, (2024, q))[0].items()
                    if fac in a.scope['facilities'] for row in rows}
        for ident in sorted(admitted-{prior}):
            if not re.fullmatch(r'[A-Z0-9]{3,10}-[A-F0-9]{32}', ident):
                raise ValueError('Unexpected identifier in verified roster')
            a.call('stack_'+ident, a.scope['endpoint']+'?'+urlencode(dict(planId=ident, reportedValuesOnly='true')), 700000)
    return len(a.budget.records())


def orbit_key(a, gas, day, orbit):
    stamp = day.replace('-', '')
    product = PRODUCT[gas]
    prefix = f'OFFL/{product}/{day.replace("-", "/")}/S5P_OFFL_{product}_{stamp}'
    note, body = a.call(f'catalog_{gas}_{orbit}', MEEO+'?'+urlencode(
        {'list-type': '2', 'max-keys': '24', 'prefix': prefix}), 120000)
    if note['code'] != 200:
        raise ValueError('Original OFFL list request failed')
    keys = [e.text for e in ElementTree.fromstring(body).iter() if e.tag.rsplit('}', 1)[-1] == 'Key' and e.text]
    pattern = rf'{re.escape(prefix)}T\d{{6}}_{stamp}T\d{{6}}_{orbit}_\d{{2}}_\d{{6}}_\d{{8}}T\d{{6}}\.nc'
    matching = [key for key in keys if re.fullmatch(pattern, key)]
    if len(matching) != 1 or (gas == 'SO2' and '_020500_' not in matching[0]):
        raise ValueError('Exactly one original versioned OFFL product is required')
    return matching[0]


def scene(a, gas, day, orbit, keep, use_previous=False):
    sys.path.insert(0, str(previous_private()/'reader'))
    import h5py

    identifier = f'{gas}_{orbit}'
    result = OUT / f'V86_NATIVE_{identifier}.json'
    if result.exists():
        old = load(result)
        if old['scope_sha256'] != a.budget.pin:
            raise ValueError('Scene scope changed')
        return old['state']
    if use_previous:
        head = load(V85/f'V85_L2_HEAD_{gas}_RECEIPT.json')
        key = head['url'].removeprefix(MEEO)
        if f'_{orbit}_' not in key or day.replace('-', '/') not in key or '_020500_' not in key:
            raise ValueError('Previously pinned original product differs')
    else:
        key = orbit_key(a, gas, day, orbit)
        head, _ = a.call('head_'+identifier, MEEO+quote(key, safe='/'), 15000, method='HEAD')
    if head['code'] != 200 or not head['etag'] or not head['length']:
        raise ValueError('Prior source identity could not be pinned')
    length = int(head['length'])
    prefix = 'range_'+identifier+'_'

    def get(start, end):
        spent = sum(row['bytes'] or 0 for row in a.budget.records() if row['purpose'].startswith(prefix))
        key = f'{prefix}{start}_{end}'
        if not (OUT/f'V86_{key.upper()}_RECEIPT.json').exists() and spent+end-start+1 > a.scope['per_scene_budget_bytes']:
            raise ValueError('Per-scene range cap')
        note, body = a.call(key, head['url'], end-start+1, headers={
            'If-Match': head['etag'], 'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'})
        if (note['code'] != 206 or note.get('etag') != head['etag'] or len(body) != end-start+1
                or note.get('range') != f'bytes {start}-{end}/{length}'):
            raise ValueError('Exact immutable ancillary byte range unavailable')
        return body

    reader = RangeReader(length, a.scope['range_block'], get)
    if use_previous:
        reader.cache = reuse_ranges(gas, head, reader.block, include_recovery=True, include_final=True)
    pick = dict(preferred_point=a.scope['preferred_point'], representative_footprints_per_product=keep)
    pin = dict(asset_key=key, object_etag=head['etag'], object_bytes=length, scope_sha256=a.budget.pin)
    collected = {}

    def checkpoint(packet):
        collected.update(packet)
        atomically(OUT/f'V86_NATIVE_{identifier}_PARTIAL.json', dict(packet, **pin))

    try:
        with h5py.File(reader, 'r', rdcc_nbytes=32_000_000) as file:
            collected = read_scene(file, gas, pick, a.scope['fields'][gas], checkpoint)
        state = 'NATIVE_ANCILLARIES_READ'
    except (OSError, ValueError, KeyError) as exc:
        state = f'{type(exc).__name__}: {str(exc)[:160]}'
    finally:
        reader.close()
    atomically(result, dict(collected, **pin, state=state))
    return state


def native():
    with Acquisition('native') as a:
        scope = a.scope
        items = [('SO2', scope['first_date'], scope['first_orbit'], 1, True)]
        items.extend((gas, scope['last_date'], scope['last_orbit'], scope['last_footprints_per_species'], False)
                     for gas in ('NO2', 'CO', 'SO2'))
        result = {}
        for gas, day, orbit, keep, reuse in items:
            try:
                result[f'{gas}_{orbit}'] = scene(a, gas, day, orbit, keep, use_previous=reuse)
            except (ValueError, OSError) as exc:
                result[f'{gas}_{orbit}'] = f'{type(exc).__name__}: {str(exc)[:160]}'
        atomically(OUT/'V86_NATIVE_STATUS.json', result)
    return result


def load_v86_ranges(a, reader, identifier, head, stage='V86_RANGE'):
    for path in sorted(OUT.glob(f'{stage}_{identifier}_*_RECEIPT.json')):
        row = load(path)
        if row['code'] != 206 or 'file' not in row:
            continue
        if row['etag'] != head['etag'] or row['url'] != head['url']:
            raise ValueError('Ancillary cache lost its original object pin')
        match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', row['range'])
        first, last, length = map(int, match.groups())
        body = checked_asset(a.store, row).read_bytes()
        if first % reader.block or length != reader.length or len(body) != last-first+1:
            raise ValueError('Malformed stored block')
        for offset in range(0, len(body), reader.block):
            part = body[offset:offset+reader.block]
            k = (first+offset)//reader.block
            if k in reader.cache and reader.cache[k] != part:
                raise ValueError('Cached byte ranges disagree')
            reader.cache[k] = part


def sparse_field(file, field, rows, scene_shape):
    for group in GROUPS:
        if group not in file or field not in file[group]:
            continue
        ds = file[group][field]
        if ds.shape[:3] == tuple(scene_shape):
            values = [numeric(ds, (0, r['scanline'], r['ground_pixel'])) for r in rows]
            for row, (value, _) in zip(rows, values, strict=True):
                row[field] = clean(value)
            return dict(path=ds.name, units=values[0][1], shape=list(ds.shape), varying='footprint')
        if 0 < ds.size <= 2048:
            value, unit = numeric(ds, ())
            return dict(path=ds.name, units=unit, shape=list(ds.shape), constant=clean(value))
    return None


def sparse_recovery():
    sys.path.insert(0, str(previous_private()/'reader'))
    import h5py

    with Acquisition('sparse') as a:
        for ident, fields in a.scope['cases'].items():
            result = OUT/f'V86_SPARSE_{ident}.json'
            if result.exists():
                continue
            gas, orbit = ident.split('_')
            basis = load(OUT/f'V86_NATIVE_{ident}.json')
            old = orbit == '30346'
            head = load(V85/f'V85_L2_HEAD_{gas}_RECEIPT.json' if old else OUT/f'V86_HEAD_{ident}_RECEIPT.json')
            if basis['object_etag'] != head['etag'] or head['url'] != MEEO+quote(basis['asset_key'], safe='/'):
                raise ValueError('Native coordinates no longer match pinned object')
            prefix = f'sparse_range_{ident}_'
            errors = {}
            def get(start, end):
                spent = sum(r['bytes'] or 0 for r in a.budget.records() if r['purpose'].startswith(prefix))
                name = prefix+f'{start}_{end}'
                if not (OUT/f'V86_{name.upper()}_RECEIPT.json').exists() and spent+end-start+1>a.scope['max_new_bytes_per_scene']:
                    raise ValueError('Sparse per-scene cap')
                note, body = a.call(name, head['url'], end-start+1, headers={
                    'Range': f'bytes={start}-{end}', 'If-Match': head['etag'], 'Accept-Encoding': 'identity'})
                if (note['code'] != 206 or note.get('etag') != head['etag'] or len(body) != end-start+1
                        or note.get('range') != f'bytes {start}-{end}/{head["length"]}'):
                    raise ValueError('Requested immutable sparse range unavailable')
                return body

            reader = RangeReader(int(head['length']), 131072, get)
            if old:
                reader.cache = reuse_ranges(gas, head, reader.block, include_recovery=True, include_final=True)
            load_v86_ranges(a, reader, ident, head)
            qa_gate = .75 if gas == 'NO2' else .50
            eligible = [r for r in basis['pixels'] if (r.get('qa_value') or 0) > qa_gate]
            try:
                with h5py.File(reader, 'r', rdcc_nbytes=32_000_000) as file:
                    for field in fields:
                        if field in basis['metadata']:
                            continue
                        rows = basis['pixels'] if ('cloud' in field or 'solar' in field) else eligible
                        if not rows:
                            errors[field] = 'ALL_GEOGRAPHICALLY_SELECTED_PIXELS_FAIL_QA'
                            continue
                        try:
                            meta = sparse_field(file, field, rows, basis['native_axes'])
                            if meta is None:
                                errors[field] = 'FIELD_NOT_PRESENT'
                            else:
                                basis['metadata'][field] = meta
                        except (ValueError, OSError, KeyError) as exc:
                            errors[field] = f'{type(exc).__name__}: {str(exc)[:160]}'
            finally:
                reader.close()
            atomically(result, dict(basis, sparse_errors=errors, sparse_scope_sha256=a.budget.pin))
    return len(a.budget.records())


def no2_range_recovery():
    sys.path.insert(0, str(previous_private()/'reader'))
    import h5py

    with Acquisition('no2_range') as a:
        ident = a.scope['identifier']
        basis = load(OUT/f'V86_SPARSE_{ident}.json')
        head = load(OUT/f'V86_HEAD_{ident}_RECEIPT.json')
        if basis['object_etag'] != head['etag']:
            raise ValueError('Original product identity differs')
        start, end = a.scope['required_range']
        last = int(head['length'])
        def get(first, stop):
            if (first, stop) != (start,end):
                raise ValueError(f'Additional bytes required outside the recovery pin {first}-{stop}')
            note, body = a.call(f'no2_retry_{start}_{end}',head['url'],end-start+1,headers={
                'Range':f'bytes={start}-{end}','If-Match':head['etag'],'Accept-Encoding':'identity'})
            if (note['code'] != 206 or note.get('etag') != head['etag']
                    or note.get('range') != f'bytes {start}-{end}/{last}' or len(body) != end-start+1):
                raise ValueError('Immutable range remains incomplete')
            return body
        reader = RangeReader(last,131072,get)
        load_v86_ranges(a,reader,ident,head)
        load_v86_ranges(a,reader,ident,head,stage='V86_SPARSE_RANGE')
        try:
            with h5py.File(reader,'r',rdcc_nbytes=32_000_000) as file:
                rows = [r for r in basis['pixels'] if (r.get('qa_value') or 0)>.75]
                basis['metadata']['averaging_kernel'] = sparse_field(file,'averaging_kernel',rows,basis['native_axes'])
            basis['exact_range_recovery_state'] = 'NATIVE_KERNEL_AVAILABLE'
        except (ValueError,OSError) as exc:
            basis['exact_range_recovery_state'] = str(exc)
        finally:
            reader.close()
        atomically(OUT/f'V86_RANGE_RECOVERY_{ident}.json',dict(basis,range_scope_sha256=a.budget.pin))
        return basis['exact_range_recovery_state']


def no2_chunks():
    sys.path.insert(0,str(previous_private()/'reader'))
    import h5py

    with Acquisition('no2_chunks') as a:
        scope=a.scope
        ident=scope['identifier']
        basis=load(OUT/f'V86_RANGE_RECOVERY_{ident}.json')
        head=load(OUT/f'V86_HEAD_{ident}_RECEIPT.json')
        existing=load(OUT/'V86_NO2_RETRY_39321600_40894463_RECEIPT.json')
        if basis['object_etag']!=head['etag'] or existing['etag']!=head['etag']:
            raise ValueError('Pinned orbit identity changed')
        length=int(head['length'])
        def offline(first,last):
            raise ValueError(f'Unregistered missing through all native chunks {first}-{last}')
        reader=RangeReader(length,131072,offline)
        load_v86_ranges(a,reader,ident,head)
        load_v86_ranges(a,reader,ident,head,'V86_SPARSE_RANGE')

        def fill(start,body):
            for i in range(0,len(body),reader.block):
                k=(start+i)//reader.block
                if k in reader.cache:
                    raise ValueError('Overlapping existing block in missing-range plan')
                reader.cache[k]=body[i:i+reader.block]

        fill(39321600,checked_asset(a.store,existing).read_bytes())
        rows=[r for r in basis['pixels'] if r['qa_value']>.75]
        if [[r['scanline'],r['ground_pixel']] for r in rows] != [scope['point']]:
            raise ValueError('Previously admitted NO2 footprint differs')
        try:
            with h5py.File(reader,'r') as file:
                ds=file[scope['dataset_path']]
                if list(ds.chunks)!=scope['compressed_chunk_layout'] or list(ds.shape)!=scope['native_dimensions']:
                    raise ValueError('Native kernel chunk shape differs')
                bounds=[ds.id.get_chunk_info_by_coord((0,*scope['point'],layer)) for layer in range(0,ds.shape[-1],ds.chunks[-1])]
                if [[x.byte_offset,x.size] for x in bounds]!=scope['chunk_byte_offset_and_length']:
                    raise ValueError('Native HDF5 chunk locations differ')
            for start,end in scope['uncached_ranges']:
                note,body=a.call(f'no2_chunk_{start}_{end}',head['url'],end-start+1,headers={
                    'Range':f'bytes={start}-{end}','If-Match':head['etag'],'Accept-Encoding':'identity'})
                if (note['code']!=206 or note.get('etag')!=head['etag'] or len(body)!=end-start+1
                        or note.get('range')!=f'bytes {start}-{end}/{length}'):
                    raise ValueError('Original NO2 compressed block failed immutable transfer')
                fill(start,body)
            with h5py.File(reader,'r') as file:
                basis['metadata']['averaging_kernel']=sparse_field(file,'averaging_kernel',rows,basis['native_axes'])
            basis['chunk_recovery_state']='NATIVE_KERNEL_AVAILABLE'
        except (ValueError,OSError) as exc:
            basis['chunk_recovery_state']=str(exc)
        finally:
            reader.close()
        atomically(OUT/f'V86_CHUNK_RECOVERY_{ident}.json',dict(basis,chunk_scope_sha256=a.budget.pin))
    return basis['chunk_recovery_state']


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    modes = {'industrial': industrial, 'native': native, 'industrial_recovery': industrial_recovery,
             'sparse': sparse_recovery, 'stack': stack_recovery, 'no2_range': no2_range_recovery,
             'no2_chunks':no2_chunks}
    cli.add_argument('track', choices=modes)
    print(json.dumps(modes[cli.parse_args().track]()))
