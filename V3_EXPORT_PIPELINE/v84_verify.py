"""Independently verify V8.4 qualification, resources and frozen seals."""

import argparse
from collections import Counter, defaultdict
from math import isclose
from time import perf_counter

import numpy as np

from .contract import ROOT, digest
from .v76_ads import atomically, sealed_scope
from .v76_qualification import checked_asset
from .v82_provenance import timing
from .v83_acquire import OUT as V83
from .v83_verify import load, run as verify_v83, table
from .v84_acquire import OUT, private

REGISTRY=ROOT/'V3A_EXPERIMENT_REGISTRY.json'
PHASE='v8_4_us_emission_sources_and_chennai_operator'


def budgets():
    stages={
        'CAMS':('CHENNAI_SCOPE','CHENNAI_REQUEST'),
        'EPA':('US_SCOPE','US_RECOVERY'),
        'PM25_site':('ONSET_STATION_SCOPE','US_ONSET_STATION_SCOPE'),
        'HRRR_and_background':('CONTEXT_SCOPE','CONTEXT'),
    }
    receipts={}
    for name,(source,ledger) in stages.items():
        scope,pin=sealed_scope(OUT/f'V84_{source}.json')
        attempts=load(OUT/f'V84_{ledger}_LEDGER.json')
        evidence=timing(attempts)
        if (evidence['attempts']>scope['total_attempt_limit'] or evidence['received_bytes']>scope['max_received_bytes']
                or evidence['span_seconds']>scope['max_wall_seconds'] or any('openaq' in r['host'] or r['pin']!=pin
                    or r['end'] is None for r in attempts)):
            raise ValueError('Stage resources exceed the sealed allowance')
        counts=Counter(r['track'] for r in attempts)
        if any(counts[k]>n for k,n in scope['request_limit_by_track'].items()):
            raise ValueError('Channel allowance exceeded')
        receipts[name]=evidence
        if name=='EPA':
            prefix=load(OUT/'V84_US_PRIMARY_LEDGER.json')
            if attempts[:len(prefix)]!=prefix:
                raise ValueError('The original EPA route or its failures changed')
        if name=='CAMS':
            submitted=[r for r in attempts if r['method']=='POST']
            expected=['profile','surface']
            found=[r['track'] for r in submitted]
            profile_transfer=next(r for r in attempts if r['track']=='profile' and r['purpose']=='download result')
            if found!=expected or submitted[1]['start']<profile_transfer['end']:
                raise ValueError('Duplicate or overlapping provider jobs')
    return receipts


def numerical_audit():
    rows=table(OUT/'V84_CHENNAI_MASS_CLOSURE.csv')
    c=load(OUT/'V84_CHENNAI_OPERATOR_VERIFICATION.json')
    if c['geometry_receipt_sha256']!=digest(OUT/'V84_CHENNAI_MASS_CLOSURE.csv'):
        raise ValueError('Column evidence seal differs')
    seen=set(); groups=defaultdict(list)
    for r in rows:
        case=(r['species'],r['step'],r['lat'],r['lon'])
        if case in seen:
            raise ValueError('Duplicate column comparison')
        seen.add(case)
        residual=(float(r['integrated_mol_m2'])-float(r['archived_mol_m2']))/float(r['archived_mol_m2'])
        if not isclose(residual,float(r['relative_delta']),abs_tol=1e-12):
            raise ValueError('Archived column comparison differs')
        groups[r['species']].append(abs(residual))
    for g,values in groups.items():
        if not isclose(np.quantile(values,.95),c['closure'][g]['p95_absolute_relative_delta'],abs_tol=1e-12):
            raise ValueError('Quantile summary differs')
    mass=table(OUT/'V84_CEMS_QUALIFICATION.csv')
    gas=table(OUT/'V84_AQS_GAS_QUALIFICATION.csv')
    onset=table(OUT/'V84_PM_ONSET_SUPPORT.csv')
    candidates=table(OUT/'V84_SO2_BACKGROUND_CANDIDATES.csv')
    for r in table(OUT/'V84_HRRR_POINT_CHECK.csv'):
        u,v=float(r['wind_east_m_s']),float(r['wind_north_m_s'])
        if not isclose(np.hypot(u,v),float(r['speed_m_s']),abs_tol=1e-10):
            raise ValueError('Rotated wind speed does not reproduce')
    return dict(column_comparison_cases=len(rows),cems_unit_hours=sum(int(r['unit_hours']) for r in mass),
                cems_measured_full_unit_hours=sum(int(r['so2_measured_full_unit_hours']) for r in mass),
                aqs_near_source_finite_hours=sum(int(r['finite_designated_method_hours']) for r in gas),
                aqs_reference_finite_hours=sum(int(r['finite_designated_method_hours']) for r in candidates),
                distinct_pm25_onsets=sum(int(r['episode_count']) for r in onset if r['episode_count']))


def run():
    start=perf_counter()
    prior=verify_v83()
    index=load(REGISTRY)
    v83_index=index['v8_3_source_qualification_and_no2_phase']['artifacts_sha256']
    for path,want in v83_index.items():
        if digest(ROOT/path)!=want:
            raise ValueError('Frozen V8.3 evidence differs')
    lookup=load(V83/'V83_READONLY_COLLECTOR_VERIFICATION.json')
    current=load(OUT/'V84_READONLY_COLLECTOR_VERIFICATION.json')
    comparable=('tasks','authorized_protocol_sha256','sensor','budget_gets','budget_storage_bytes',
                'current_claims','current_poll_receipts','current_final_exists','openaq_requests_from_this_check')
    if any(current[k]!=lookup[k] for k in comparable):
        raise ValueError('Unexpected change in scheduled collector evidence')
    assets=0
    for note in OUT.glob('*RECEIPT.json'):
        r=load(note)
        if 'file' in r:
            checked_asset(private(),r)
            assets+=1
    evidence=dict(prior_artifact_entries=prior['all_predecessor_entries']+len(v83_index),
                  independent_bundle_sha256=prior['independent_bundle_sha256'],
                  independent_protocol_sha256=prior['independent_protocol_sha256'],
                  v5_2_seals=prior['v5_2_entries'],verified_input_assets=assets,
                  **numerical_audit(),resource_stages=budgets(),collector_tasks=len(current['tasks']),
                  openaq_requests=0,protected_targets_read=False,
                  private_storage_bytes=sum(p.stat().st_size for p in private().iterdir() if p.is_file()),
                  seconds=perf_counter()-start)
    path=OUT/'V84_VERIFICATION.json'
    if not path.exists():
        atomically(path,evidence)
    return evidence


def register():
    evidence=load(OUT/'V84_VERIFICATION.json')
    if '422 passed' not in (OUT/'V84_FULL_TESTS.log').read_text(encoding='utf-8-sig'):
        raise ValueError('Complete test evidence is missing')
    audit=OUT/'outputs/metrics'
    notes=OUT/'outputs/logs'
    for path in (audit,notes):
        path.mkdir(parents=True,exist_ok=True)
    atomically(audit/'data_audit.json',dict(us=load(OUT/'V84_US_QUALIFICATION.json'),
                atmosphere=load(OUT/'V84_CHENNAI_OPERATOR_VERIFICATION.json'),
                background=load(OUT/'V84_CONTEXT_VERIFICATION.json'),verified=evidence))
    (notes/'data_audit.md').write_text(
        '# V8.4 data audit\n\n'
        '[Scientific qualification](../../V84_RESEARCH_DECISION.md) and [the numerical verification](../metrics/data_audit.json) '
        'document measurement quality, archived issue evidence, pressure interfaces, bounded support and unresolved gates.\n',
        encoding='utf-8')
    manifest={}
    sources=[*sorted((ROOT/'V3_EXPORT_PIPELINE').glob('v84_*.py')),
             *sorted((ROOT/'V3_EXPORT_PIPELINE/tests').glob('test_v84_*.py')),
             ROOT/'docs/adr/043_v84_emission_vintage_and_column_operator.md']
    for path in sorted([p for p in OUT.rglob('*') if p.is_file() and not p.name.endswith('.part')]+sources):
        manifest[path.relative_to(ROOT).as_posix()]=digest(path)
    index=load(REGISTRY)
    entry=dict(status='SOURCE_AND_OPERATOR_QUALIFIED_NO_FORECAST_MODEL_PROMOTION',
               artifact_dir=OUT.relative_to(ROOT).as_posix(),cohorts_protected=True,
               real_cems_unit_hours=evidence['cems_unit_hours'],source_receptor_models_fitted=0,
               local_no2_ambient_hours=48,experimental_pm25_onsets=evidence['distinct_pm25_onsets'],
               new_column_target_access=False,original_120h_failure_preserved=True,openaq_requests=0,
               artifacts_sha256=manifest)
    if PHASE in index:
        if index[PHASE]!=entry:
            raise ValueError('A sealed V8.4 registry artifact has changed')
    else:
        index[PHASE]=entry
        atomically(REGISTRY,index)
    return len(manifest)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--register',action='store_true')
    print({'registered_artifacts':register()} if parser.parse_args().register else run())
