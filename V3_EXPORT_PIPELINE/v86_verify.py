"""Verify qualification artifacts, source budgets, and frozen predecessor seals."""

from collections import Counter
from datetime import UTC,datetime
import argparse

from .contract import ROOT,digest
from .v76_ads import atomically,sealed_scope
from .v76_qualification import checked_asset
from .v82_provenance import timing
from .v84_verify import REGISTRY,table
from .v85_acquire import OUT as V85
from .v85_verify import run as verify_v85
from .v86_acquire import OUT,load,private

PHASE='v8_6_clock_aligned_industrial_and_two_orbit_operator'
STAGES=('industrial','industrial_recovery','stack','native','sparse','no2_range','no2_chunks')


def run():
    before=verify_v85()
    registry=load(REGISTRY)
    earlier=registry['v8_5_native_observation_operator_and_receptor_screen']['artifacts_sha256']
    for pathname,hash_ in earlier.items():
        if digest(ROOT/pathname)!=hash_:
            raise ValueError('V8.5 artifact changed: '+pathname)
    received={}
    hash_bodies=0
    stages={}
    for stage in STAGES:
        scope,pin=sealed_scope(OUT/f'V86_{stage.upper()}_SCOPE.json')
        records=load(OUT/f'V86_{stage.upper()}_LEDGER.json')
        stage_cost=timing(records)
        if (stage_cost['attempts']>scope['total_attempt_limit'] or stage_cost['received_bytes']>scope['max_received_bytes']
                or stage_cost['span_seconds']>scope['max_wall_seconds']
                or any(r['pin']!=pin or r['end'] is None or 'openaq' in r['host'] for r in records)):
            raise ValueError('Source budget or scope differs')
        stages[stage]=stage_cost
        received[pin]={r['purpose']:r for r in records}
    for path in OUT.glob('*_RECEIPT.json'):
        row=load(path)
        name=path.stem.removeprefix('V86_').removesuffix('_RECEIPT').casefold()
        billed=next((val for key,val in received[row['scope_sha256']].items() if key.casefold()==name),None)
        if billed is None or (billed['bytes'],billed['status'])!=(row['bytes'],row['code']):
            raise ValueError('Receipt has no matched acquisition record')
        if 'file' in row:
            checked_asset(private(),row)
            hash_bodies+=1
    ops=load(OUT/'V86_NATIVE_OPERATOR_VERIFICATION.json')
    industrial=load(OUT/'V86_INDUSTRIAL_QUALIFICATION.json')
    cases=table(OUT/'V86_NATIVE_OPERATOR_SUPPORT.csv')
    if len(cases)!=ops['cases'] or len({(r['orbit'],r['species'],r['scanline'],r['ground_pixel']) for r in cases})!=len(cases):
        raise ValueError('Native pilot footprint roster differs')
    for gas in ops['by_species']:
        counts=Counter(r['support'] for r in cases if r['species']==gas)
        if (counts['COMPLETE_NATIVE_PRESSURE']!=ops['by_species'][gas]['strict_complete'] or
                counts['COMMON_PRESSURE_ONLY']!=ops['by_species'][gas]['pressure_partial']):
            raise ValueError('Native pressure classifications differ')
    for row in cases:
        full=row['support']=='COMPLETE_NATIVE_PRESSURE'
        if full!=bool(row['full_kernel_mol_m2']) or (full and float(row['maximum_gap_pa'])>.01):
            raise ValueError('Incomplete pressure support marked complete')
    transport=table(OUT/'V86_OBSERVED_TRANSPORT_SUPPORT.csv')
    for cluster,summary in industrial['by_cluster'].items():
        matches=[r for r in transport if r['cluster']==cluster and r['matched_observed_emissions']=='True']
        if len(matches)!=summary['emission_transport_pairs'] or len({r['local_day'] for r in matches})!=summary['emission_transport_days']:
            raise ValueError('Transport support does not reconcile')
    check=load(OUT/'V86_COLLECTOR_READONLY.json')
    old=load(V85/'V85_READONLY_COLLECTOR_VERIFICATION.json')
    if (check['protocol_sha256']!=old['authorized_protocol_sha256'] or check['sensor']!=old['sensor']
            or len(check['tasks'])!=len(old['tasks']) or check['extra_openaq_requests']
            or check['value_file_digest_mismatches'] or check['storage_bytes']>old['budget_storage_bytes']
            or check['claims']>old['budget_gets'] or check['actual_logged_gets']>check['claims']
            or not check['storage_non_reparse'] or not check['storage_acl_protected']):
        raise ValueError('Collector custody or budget differs')
    if ops['retrieval_values_read'] or ops['outcomes_scored'] or industrial['scored_cases'] or industrial['fitted_models']:
        raise ValueError('Unauthorized outcome evidence')
    return dict(verification_utc=datetime.now(UTC).isoformat(),
                predecessor_seal_entries=before['predecessor_seal_entries']+len(earlier),
                v5_2_seals=before['v5_2_seals'],independent_protocol_sha256=before['independent_protocol_sha256'],
                independent_bundle_sha256=before['independent_bundle_sha256'],
                cumulative_new_source_requests=sum(r['attempts'] for r in stages.values()),
                received_bytes=sum(r['received_bytes'] for r in stages.values()),
                failed_or_capped_responses=sum(r['failed_http'] for r in stages.values()),
                cache_bytes=sum(p.stat().st_size for p in private().glob('*.payload')),
                body_hashes_verified=hash_bodies,resource_stages=stages,
                collector_read_only=True,additional_openaq_requests=0,scored_cases=0,protected_target_access=False,
                evidence=dict(native=ops,industrial=industrial))


def register():
    path=OUT/'V86_VERIFICATION.json'
    if not path.exists():
        atomically(path,run())
    report=load(path)
    summary=OUT/'outputs/metrics/data_audit.json'
    notes=OUT/'outputs/logs/data_audit.md'
    for p in (summary,notes):
        p.parent.mkdir(parents=True,exist_ok=True)
    atomically(summary,report['evidence'])
    notes.write_text('# V8.6 raw-data audit\n\n[Measured qualification and stop decisions](../../V86_RESEARCH_DECISION.md)\n\n'
                     '[Machine-readable checks](../metrics/data_audit.json)\n',encoding='utf-8')
    files=list(OUT.rglob('*'))
    files.extend((ROOT/'V3_EXPORT_PIPELINE').glob('v86_*'))
    files.extend((ROOT/'V3_EXPORT_PIPELINE/tests').glob('test_v86_*.py'))
    files.append(ROOT/'docs/adr/045_v86_clock_aligned_transport_and_two_orbit_operator.md')
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files) if p.is_file()}
    registry=load(REGISTRY)
    row=dict(status='NATIVE_SO2_ON_TWO_ORBITS_AND_TRANSPORT_SUPPORT_NO_FORECAST_GATE',
             directory=OUT.relative_to(ROOT).as_posix(),artifacts_sha256=hashes,
             fits=0,scoring=0,collector_read_only=True,extra_openaq_requests=0)
    if PHASE in registry and registry[PHASE]!=row:
        raise ValueError('Previously registered V8.6 evidence differs')
    if PHASE not in registry:
        registry[PHASE]=row
        atomically(REGISTRY,registry)
    return len(hashes)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--register',action='store_true')
    print({'artifacts_verified':register()} if parser.parse_args().register else run())
