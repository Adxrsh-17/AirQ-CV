"""Verify V7.6 locally, without contacting data services or fitting models."""

import argparse
import csv
from datetime import UTC, datetime
import json
import re
from time import perf_counter

from .contract import ROOT, digest
from .v70_prospective import confirmation
from .v74_verify import predecessor_hashes
from .v76_ads import OUT, atomically, private, sealed_scope
from .v76_qualification import checked_asset, qualification, regional_qualification, us_qualification


def load(path):
    return json.loads(path.read_text('utf-8-sig'))


def grid_status():
    status = {}
    for stem in ('GLOBAL_SURFACE','GLOBAL_PROFILE','REGIONAL'):
        scope, pin = sealed_scope(OUT/f'V76_{stem}_SCOPE.json')
        initial = load(OUT/f'V76_{stem}_ACQUISITION.json')
        retry_candidates = [OUT/f'V76_{stem}_RETRY_ACQUISITION.json',OUT/f'V76_{stem}_RETRY_LAST_POLL.json']
        retry_path = next((path for path in retry_candidates if path.exists()),None)
        retry = load(retry_path) if retry_path else None
        if initial['scope_sha256'] != pin or (retry and retry['scope_sha256'] != pin):
            raise ValueError('Unexpected gridded request receipt')
        entry = dict(scope_sha256=pin,dataset=scope['dataset'],initial=initial,retry=retry,
                     resume_without_new_post=bool(retry and retry['status']=='IN_PROGRESS'))
        if retry and retry['status']=='DOWNLOADED':
            asset = checked_asset(private(),dict(retry,file=stem+scope['extension']))
            entry['verified_bytes'] = asset.stat().st_size
            if stem=='REGIONAL':
                entry['field_audit'] = regional_qualification(asset,scope)
        else:
            entry['verified_bytes'] = 0
        status[stem] = entry
    return status


def preservation():
    results = predecessor_hashes()
    registry = load(ROOT/'V3A_EXPERIMENT_REGISTRY.json')
    additional = 0
    for name, entry in registry.items():
        if name.startswith(('v7_4_','v7_5_')):
            for path, want in entry['artifacts_sha256'].items():
                if digest(ROOT/path) != want:
                    raise ValueError(f'Frozen predecessor differs: {path}')
                additional += 1
    results['additional_v74_v75'] = additional
    results['total'] += additional
    conf, _, seal = confirmation()
    return dict(preservation=results, independent_protocol_sha256=seal,
                independent_bundle_sha256=conf['bundle_sha256'])


def verify(record):
    started = perf_counter()
    france, rows = qualification()
    us = us_qualification()
    previous = load(OUT/'V76_PAYLOAD_QUALIFICATION.json')
    qualification_seconds = previous['france'].pop('station_support_seconds')
    france.pop('station_support_seconds')
    if france != previous['france'] or us != previous['us']:
        raise ValueError('Offline payload reconstruction differs')
    with (OUT/'V76_STATION_SUPPORT.csv').open(encoding='utf-8', newline='') as f:
        delivered = list(csv.DictReader(f))
    expected = [{key:str(row[key]) if key in row else '' for key in delivered[0]} for row in rows]
    if delivered != expected:
        raise ValueError('Station support table differs')
    plan, plan_sha = sealed_scope(OUT/'V76_EXPANDED_BENCHMARK_PROTOCOL.json')
    if plan['status'] != 'CONDITIONALLY_REGISTERED_NO_ACQUISITION_FIT_OR_SCORE':
        raise ValueError('Conditional model-fitting boundary differs')
    historical = ROOT/'experiments/AIRQ_ASTRA_V7_5_DATA_ACQUISITION_20261204'
    state = load(OUT/'V76_READONLY_CAPTURE_VERIFICATION.json')
    preceding = load(historical/'V75_READONLY_CAPTURE_VERIFICATION.json')
    fields = ('tasks','authorized_protocol_sha256','sensor','budget_gets','budget_storage_bytes',
              'current_claims','current_poll_receipts','current_final_exists','openaq_requests_from_this_check')
    if (len(state['tasks'])!=4 or not all(task['ready'] for task in state['tasks'])
            or any(state[key]!=preceding[key] for key in fields)):
        raise ValueError('Scheduled OpenAQ collection evidence differs')
    storage = load(OUT/'V76_LOCAL_STORAGE_CHECK.json')
    if (not storage['under_local_appdata'] or not storage['outside_onedrive']
            or not storage['acl_inheritance_disabled'] or storage['acl_entries']!=2):
        raise ValueError('Local storage custody evidence differs')
    inherited = preservation()
    scope_names = ('POINT','ATMOSUD_SUPPLEMENT','GLOBAL_SURFACE','GLOBAL_PROFILE','REGIONAL','US')
    pins = {name:sealed_scope(OUT/f'V76_{name}_SCOPE.json')[1] for name in scope_names}
    grid_path = OUT/'V76_GRIDDED_STATUS.json'
    if record:
        grids = grid_status()
        atomically(grid_path,grids)
    else:
        grids = load(grid_path)
        regional = grids['REGIONAL']
        receipt = regional['retry']
        reread = regional_qualification(checked_asset(private(),dict(receipt,file='REGIONAL.grib')),
                                        sealed_scope(OUT/'V76_REGIONAL_SCOPE.json')[0])
        if reread != regional['field_audit']:
            raise ValueError('Regional packed forecast reconstruction differs')
    for name, entry in grids.items():
        if entry['scope_sha256'] != pins[name]:
            raise ValueError('Gridded scope verification differs')
        if entry['verified_bytes']:
            extension = sealed_scope(OUT/f'V76_{name}_SCOPE.json')[0]['extension']
            checked_asset(private(),dict(entry['retry'],file=name+extension))
    decoded_regional = OUT/'V76_REGIONAL_PAYLOAD_QUALIFICATION.json'
    if grids['REGIONAL']['field_audit'] != load(decoded_regional):
        raise ValueError('Regional forecast audit differs from original regional field read')
    us_receipt = load(OUT/'V76_US_PROBE.json')
    point_receipt = load(OUT/'V76_POINT_ACQUISITION.json')
    point_elapsed = (datetime.fromisoformat(point_receipt['asset_received_utc'])
                     - datetime.fromisoformat(point_receipt['submitted_utc'])).total_seconds()
    atmo_receipt = load(OUT/'V76_ATMOSUD_ACQUISITION.json')
    atmo_elapsed = (max(datetime.fromisoformat(item['received_utc']) for item in atmo_receipt['items'])
                    - min(datetime.fromisoformat(item['requested_utc']) for item in atmo_receipt['items'])).total_seconds()
    us_bytes = sum(us_receipt[key]['bytes'] for key in ('naqfc','airnow'))
    grid_bytes = sum(x['verified_bytes'] for x in grids.values())
    data_bytes = us_bytes+france['observation_bytes']+france['point_bytes']+grid_bytes
    test = load(OUT/'V76_TEST_EXECUTION.json')
    log = (OUT/'V76_TESTS.log').read_text('utf-8-sig')
    passed = re.findall(r'(\d+) passed(?:, \d+ warnings)? in (\S+)s',log)
    if test['exit_code'] or len(passed)!=1:
        raise ValueError('Repository test run did not pass')
    result = dict(status='BOUNDED_ACQUISITION_VERIFIED_NO_MODEL_FIT',recorded_utc=datetime.now(UTC).isoformat(),
                  france_raw_and_mos_finite_pairs=france['finite_pairs'],france_supplementary_matches=france['complete_matched_hours'],
                  france_original_site_matches=0,us_verified_matched_hours=0,model_fit_ready_datasets=0,
                  qualified_regional_fields=len(grids['REGIONAL']['field_audit']['fields']),
                  gridded_status_sha256=digest(grid_path),registered_request_scope_hashes=pins,
                  conditional_benchmark_protocol_sha256=plan_sha,data_payload_bytes=data_bytes,
                  sampled_grib_header_bytes=us_receipt['naqfc']['initial_header_bytes'],
                  total_sample_body_transfer_bytes=data_bytes+us_receipt['naqfc']['initial_header_bytes'],
                  transfer_excludes='HTTP, authorization, API metadata, cache/source documentation and protocol overhead',
                  ads_point_submission_to_saved_seconds=point_elapsed,atmosud_three_get_wall_seconds=atmo_elapsed,
                  france_cpu_seconds=qualification_seconds,scheduled_tasks_verified_read_only=len(state['tasks']),
                  unsynced_storage_check=storage,
                  scientific_collection_scope_sha256=state['authorized_protocol_sha256'],
                  collector_get_cap=state['budget_gets'],collector_storage_cap_bytes=state['budget_storage_bytes'],
                  **inherited,openaq_gets=0,communications_sent=0,model_fits_or_scoring=0,protected_targets_accessed=False,
                  repository_tests_passed=int(passed[0][0]),test_wall_seconds=test['wall_seconds'],
                  verification_wall_seconds=perf_counter()-started)
    path = OUT/'V76_VERIFICATION.json'
    if record:
        if path.exists():
            raise FileExistsError('A sealed verification is already recorded')
        atomically(path,result)
    else:
        previous = load(path)
        for key in ('recorded_utc','verification_wall_seconds'):
            result[key] = previous[key]
        if result != previous:
            raise ValueError('Combined verification result differs')
    print(json.dumps({key:result[key] for key in ('status','data_payload_bytes','total_sample_body_transfer_bytes',
                                                 'qualified_regional_fields','preservation','repository_tests_passed')}))


if __name__=='__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--record',action='store_true')
    verify(args.parse_args().record)
