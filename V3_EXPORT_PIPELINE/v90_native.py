"""Close screened overpass operators using the original archived CAMS profile."""

from collections import Counter
from datetime import datetime
import re
import sys
from time import monotonic, process_time

import numpy as np
import requests

from .v76_ads import atomically, sealed_scope
from .v76_qualification import checked_asset
from .v78_roster import write_csv
from .v80_acquire import Budget
from .v85_l2 import RangeReader, numeric
from .v88_kernel_recovery import fill
from .v88_operator import evaluate, model_closure, preferred_scene, read_models
from .v88_scope import SCOPE, private as raw88
from .v89_ads import OUT as V89, private as raw89
from .v89_native import Scene, admitted_native, old_hdf5, selection
from .v90_ads import OUT, RECEIPT, load, private

PLAN = OUT / 'V90_NATIVE_SCOPE.json'


class RecoveredScene(Scene):
    def __init__(self, orbit, scope, pin, mode):
        self.mode, self.orbit, self.scope = mode, orbit, scope
        self.old = raw88() / f'NO2_{orbit}'
        self.root = private() / f'NO2_{orbit}'
        self.root.mkdir(exist_ok=True)
        note = load(self.old / 'head.json')
        self.original = preferred_scene('NO2', orbit)
        self.length, self.etag, self.url = int(note['length']), note['etag'], note['url']
        if ((self.etag, self.length) != (self.original['object_etag'], self.original['object_length'])
                or not self.url.startswith('https://meeo-s5p.s3.eu-central-1.amazonaws.com/OFFL/')):
            raise ValueError('Native cache provenance differs')
        self.cap = scope[f'max_native_{mode}_bytes_per_orbit']
        limit = scope[f'max_native_{mode}_gets_per_orbit']
        self.budget = Budget(self.root / f'{mode}.sqlite3', dict(
            request_limit_by_track={mode: limit}, total_attempt_limit=limit), pin)
        self.reader = RangeReader(self.length, 131072, self.get)
        history = self.budget.records()
        self.started = monotonic()
        self.session = requests.Session()
        self.session.auth = lambda request: request
        for root, pattern in ((self.old, 'b_*.json'), (raw89() / self.root.name, '*.json'), (self.root, '*.json')):
            for p in root.glob(pattern):
                receipt = load(p)
                if receipt.get('code') != 206 or 'file' not in receipt:
                    continue
                a, b, n = map(int, re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', receipt['range']).groups())
                payload = checked_asset(root, receipt).read_bytes()
                if (receipt['etag'], receipt['url'], n, len(payload)) != (self.etag, self.url, self.length, b-a+1):
                    raise ValueError('Native range hash or identity differs')
                fill(self.reader, a, payload)
        if any(r['end'] is None for r in history):
            raise ValueError('Native recovery has an interrupted request reservation')

    def close(self):
        self.reader.close()
        self.session.close()
        atomically(OUT / f'V90_{self.orbit}_{self.mode.upper()}_LEDGER.json', self.budget.records())


def fringe(scene, h5py):
    cfg = scene.scope
    i, j = (scene.original['pixels'][0][key] for key in ('scanline', 'ground_pixel'))
    rows, cols = scene.original['native_axes'][1:]
    reach = cfg['native_index_radius']
    a, b = max(0, i-reach), max(0, j-reach)
    region = (0, slice(a, min(rows, i+reach+1)), slice(b, min(cols, j+reach+1)))
    with h5py.File(scene.reader, 'r') as reader:
        lat, lon, qa = (numeric(reader['PRODUCT'][name], region)[0] for name in ('latitude', 'longitude', 'qa_value'))
    # Count the entire outer radius before filtering candidates to the new annulus.
    picks, coverage, passing, edge = selection(lat, lon, qa, a, b, cfg['fixed_center'], cfg['radius_km'],
                                               cfg['minimum_native_QA_exclusive'], qa.size)
    new = [row for row in picks if row['centre_distance_km'] > cfg['initial_radius_km']]
    return dict(coverage=coverage, outer_radius_qa=passing, fringe_qa=len(new), edge_truncated=edge,
                candidates=new[:cfg['max_ranked_qa_footprints']])


def run():
    start = process_time()
    config, pin = sealed_scope(PLAN)
    original, _ = sealed_scope(SCOPE)
    receipt = load(RECEIPT)
    if receipt['status'] != 'DOWNLOADED':
        return {'status': 'NO_PREDICTOR_PAYLOAD'}
    profile = checked_asset(private(), receipt)
    surface = checked_asset(raw89(), load(V89 / 'V89_ADS_SURFACE_RECEIPT.json'))
    data, coeff, xy, absent = models = read_models({'profile':profile, 'surface':surface}, original)
    missing_profiles = [item for item in absent if item[3]]
    if missing_profiles:
        raise ValueError('Original job omitted profiled forecast fields')
    closure = model_closure(data, coeff)
    checks = []
    observations = []
    for case in original['initial']:
        gas, day, orbit = case['gas'], case['day'], case['asset']['orbit']
        if gas == 'NO2' and orbit in config['orbits']:
            continue
        record = preferred_scene(gas, orbit)
        reference = preferred_scene('NO2', orbit)['metadata'] if gas == 'SO2' else {}
        measured = [evaluate(p, record, reference, gas, datetime.fromisoformat(case['cycle']),
                             *original['steps'], data, coeff, xy) for p in record['pixels']]
        observations.extend(measured)
        checks.append(dict(gas=gas, date=day, orbit=orbit, source='V88_CACHED_POINT',
                           complete=sum(r['status']=='COMPLETE_NATIVE_PRESSURE' for r in measured)))
    sys.path.insert(0, str(old_hdf5() / 'reader'))
    import h5py
    screens = load(V89 / 'V89_NATIVE_QA_SCREEN.json')
    decisions = {}
    for orbit in config['orbits']:
        supplied = screens[orbit]
        candidates = supplied['pixels']
        if orbit == config['supplement_orbit']:
            scene = RecoveredScene(orbit, config, pin, 'screen')
            try:
                result = fringe(scene, h5py)
                if not result['edge_truncated']:
                    candidates += result['candidates']
                decisions[orbit] = result
            except (ValueError, RuntimeError, OSError, requests.RequestException) as exc:
                decisions[orbit] = dict(status='FRINGE_SCREEN_INCOMPLETE', reason=str(exc)[:135])
            finally:
                scene.close()
        if process_time()-start > config['max_processing_cpu_seconds']:
            raise ValueError('Native processing exceeded the preregistered CPU budget')
        packet = OUT / f'V90_{orbit}_OPERATORS.json'
        if packet.exists():
            evidence = load(packet)
        else:
            scene = RecoveredScene(orbit, config, pin, 'ancillary')
            try:
                evidence = admitted_native(scene, dict(pixels=candidates), h5py, models, original['steps'])
                atomically(packet, evidence)
            except (ValueError, RuntimeError, KeyError, OSError, requests.RequestException) as exc:
                evidence = dict(operators=[], status='INCOMPLETE', reason=str(exc)[:135])
                atomically(packet, evidence)
            finally:
                scene.close()
        checks.append(dict(gas='NO2', date=supplied['day'], orbit=orbit, source='V89_REGION_WITH_V90_SUPPLEMENT',
                           complete=sum(r['status']=='COMPLETE_NATIVE_PRESSURE' for r in evidence['operators'])))
        observations.extend(evidence['operators'])
    dates = sorted({r['date'] for r in checks if r['gas']=='NO2' and r['complete']>=config['minimum_full_pressure_footprints_per_origin']})
    keys = dict.fromkeys(k for row in observations for k in row)
    write_csv(OUT / 'V90_NATIVE_OPERATOR_CASES.csv', [{k:row.get(k) for k in keys} for row in observations])
    write_csv(OUT / 'V90_NATIVE_OPERATOR_ORIGINS.csv', checks)
    outcome = dict(scope_sha256=pin, profile_messages=sum(k[3]>0 for k in data),
                   surface_messages=sum(k[3]==0 for k in data), model_levels=137, model_grid_cells=len(xy),
                   coefficient_brackets=len(coeff), missing_surface_messages=len(absent), mass_closure=closure,
                   fringe_screen=decisions, state_counts=dict(Counter(r['status'] for r in observations)),
                   qualified_no2_origins=dates, passes_four_origin_gate=len(dates)>=config['min_operator_origins']
                   and len({d[5:7]<'07' for d in dates})==2, target_accesses=0, forecast_scores=0,
                   processing_cpu_seconds=process_time()-start)
    atomically(OUT / 'V90_NATIVE_QUALIFICATION.json', outcome)
    return outcome


if __name__ == '__main__':
    result = run()
    print({k:v for k,v in result.items() if k!='fringe_screen'})
