"""Check frozen predecessors, data integrity, source budgets and the operator result."""

import argparse
from collections import Counter
from datetime import datetime
from time import perf_counter
from urllib.parse import urlsplit

from .contract import ROOT,digest
from .v76_ads import atomically,sealed_scope
from .v76_qualification import checked_asset
from .v82_provenance import timing
from .v83_verify import load,table
from .v84_acquire import OUT as V84
from .v84_verify import run as verify_v84
from .v85_acquire import OUT,private

REGISTRY=ROOT/'V3A_EXPERIMENT_REGISTRY.json'
NAME='v8_5_native_observation_operator_and_receptor_screen'
STAGES={
    'receptor':('RECEPTOR','RECEPTOR_STACK'),
    'orbit_routes':('SATELLITE','SATELLITE_ANCILLARY'),
    'alternative_and_events':('ALTERNATIVES','EVENT_RECOVERY'),
    'native_ranges':('NATIVE_SCENE','NATIVE_SCENE'),
    'native_ancillary_recovery':('NATIVE_RECOVERY','NATIVE_RECOVERY'),
    'individual_pixel_recovery':('NATIVE_FINAL','NATIVE_FINAL'),
    'co_pressure_probe':('CO_PRESSURE','CO_PRESSURE'),
    'co_exact_missing_pressure_range':('CO_PRESSURE_RECOVERY','CO_PRESSURE_RECOVERY')
}


def check_resources():
    result={}; keys=set()
    for name,(scope_name,ledger_name) in STAGES.items():
        scope,pin=sealed_scope(OUT/f'V85_{scope_name}_SCOPE.json')
        ledger=load(OUT/f'V85_{ledger_name}_LEDGER.json')
        measured=timing(ledger)
        if (measured['attempts']>scope['total_attempt_limit'] or measured['received_bytes']>scope['max_received_bytes']
               or measured['span_seconds']>scope['max_wall_seconds'] or any(r['pin']!=pin or r['end'] is None or
                   'openaq' in r['host'] for r in ledger)):
            raise ValueError('Recorded attempt, byte or wall budget breached')
        for row in ledger:
            receipt_path=OUT/f'V85_{row["purpose"].upper()}_RECEIPT.json'
            receipt=load(receipt_path)
            if (receipt_path in keys or receipt['scope_sha256']!=pin or receipt['bytes']!=row['bytes'] or
                    receipt['code']!=row['status'] or receipt['method']!=row['method'] or
                    urlsplit(receipt['url']).hostname!=row['host']):
                raise ValueError('Ledger and receipt do not agree')
            keys.add(receipt_path)
        result[name]=measured
    for a,b in (('RECEPTOR','RECEPTOR_STACK'),('SATELLITE','SATELLITE_ANCILLARY'),
                ('ALTERNATIVES','EVENT_RECOVERY')):
        old=load(OUT/f'V85_{a}_LEDGER.json')
        if load(OUT/f'V85_{b}_LEDGER.json')[:len(old)]!=old:
            raise ValueError('Original budgeted request history differs')
    return result,keys


def check_operator():
    item=load(OUT/'V85_NATIVE_OPERATOR_VERIFICATION.json')
    rows=table(OUT/'V85_NATIVE_OPERATOR_CASES.csv')
    result={}
    gases=('NO2','CO','SO2')
    for g in gases:
        samples=[r for r in rows if r['species']==g]
        if len({(r['scanline'],r['ground_pixel']) for r in samples})!=len(samples):
            raise ValueError('Duplicate native pixel')
        dates={datetime.fromisoformat(r['overpass_utc']).date().isoformat() for r in samples}
        if dates!={'2023-08-22'}:
            raise ValueError('Unexpected or protected observation date')
        result[g]=dict(native_pixels=len(samples),qa_pass=sum(r['qa_eligible']=='True' for r in samples),
                       bracketed=sum(0<=float(r['fraction'])<=1 for r in samples),
                       full_operator=sum(r['strict_complete_operator']=='True' for r in samples),
                       common_pressure_operator=sum(r['evidence_tier']=='COMMON_PRESSURE_ONLY' for r in samples))
        for row in samples:
            complete=row['strict_complete_operator']=='True'
            if complete and (not row['observable_mol_m2'] or float(row['maximum_pressure_gap_pa'])>.01):
                raise ValueError('Coverage marked strict despite missing pressure')
    if result!=item['by_species'] or item['retrieval_target_reads'] or item['outcomes_scored']:
        raise ValueError('Unexpected native operator classification or target use')
    return result


def run():
    start=perf_counter()
    prior=verify_v84()
    idx=load(REGISTRY)
    artifacts=idx['v8_4_us_emission_sources_and_chennai_operator']['artifacts_sha256']
    for name,wanted in artifacts.items():
        if digest(ROOT/name)!=wanted:
            raise ValueError('Frozen V8.4 artifact changed: '+name)
    before=load(V84/'V84_READONLY_COLLECTOR_VERIFICATION.json')
    current=load(OUT/'V85_READONLY_COLLECTOR_VERIFICATION.json')
    keys=('tasks','authorized_protocol_sha256','sensor','budget_gets','budget_storage_bytes',
          'current_claims','current_poll_receipts','current_final_exists','openaq_requests_from_this_check')
    if any(current[k]!=before[k] for k in keys):
        raise ValueError('Authorized scheduler or staged artifact state differs')
    ledgers,paths=check_resources()
    stored=0
    for p in paths:
        row=load(p)
        if 'file' in row:
            checked_asset(private(),row)
            stored+=1
    operator=check_operator()
    us=load(OUT/'V85_US_SUPPORT_VERIFICATION.json')
    proof=dict(predecessor_seal_entries=prior['prior_artifact_entries']+len(artifacts),
               independent_bundle_sha256=prior['independent_bundle_sha256'],
               independent_protocol_sha256=prior['independent_protocol_sha256'],
               v5_2_seals=prior['v5_2_seals'],collector_tasks_verified=len(current['tasks']),
               openaq_requests=0,protected_targets_accessed=False,metrics_scored=0,
               native_operator=operator,verified_cached_bodies=stored,receptors=us['receptor_count_by_cluster'],
               total_requests=sum(r['attempts'] for r in ledgers.values()),
               received_bytes=sum(r['received_bytes'] for r in ledgers.values()),resource_stages=ledgers,
               private_payload_bytes=sum(p.stat().st_size for p in private().glob('*.payload')),
               verification_seconds=perf_counter()-start)
    receipt=OUT/'V85_VERIFICATION.json'
    if not receipt.exists():
        atomically(receipt,proof)
    return proof


def register():
    proof=load(OUT/'V85_VERIFICATION.json')
    assay=OUT/'outputs/metrics'
    log=OUT/'outputs/logs'
    assay.mkdir(parents=True,exist_ok=True)
    log.mkdir(parents=True,exist_ok=True)
    atomically(assay/'data_audit.json',dict(verification=proof,source=load(OUT/'V85_US_SUPPORT_VERIFICATION.json'),
                                          native=load(OUT/'V85_NATIVE_OPERATOR_VERIFICATION.json')))
    (log/'data_audit.md').write_text(
        '# Raw data audit\n\n'
        '[Receptor and operator qualification](../../V85_RESEARCH_DECISION.md) records signed support, '
        'native quality and pressure coverage. [Data audit receipt](../metrics/data_audit.json) preserves the measured gates.\n',
        encoding='utf-8')
    files=list(OUT.rglob('*'))
    files.extend((ROOT/'V3_EXPORT_PIPELINE').glob('v85_*.py'))
    files.extend((ROOT/'V3_EXPORT_PIPELINE/tests').glob('test_v85_*.py'))
    files.append(ROOT/'docs/adr/044_v85_industrial_receivers_and_native_scene_alignment.md')
    manifest={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files) if p.is_file() and not p.name.endswith('.part')}
    idx=load(REGISTRY)
    row=dict(status='NATIVE_NO2_CO_OPERATORS_AND_TWO_CLUSTER_GEOMETRY_NO_SCORING',
             directory=OUT.relative_to(ROOT).as_posix(),native_pixels=36,fit_jobs=0,
             operator=proof['native_operator'],receptors=proof['receptors'],protected_data_access=False,
             openaq_requests=0,artifacts_sha256=manifest)
    if NAME in idx:
        if idx[NAME]!=row:
            raise ValueError('V8.5 registered evidence changed')
    else:
        idx[NAME]=row
        atomically(REGISTRY,idx)
    return len(manifest)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--register',action='store_true')
    print({'artifacts':register()} if cli.parse_args().register else run())
