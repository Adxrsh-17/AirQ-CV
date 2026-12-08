"""Reconcile the research corpus, acquisition ledger, and frozen predecessor seals."""

import argparse
from datetime import UTC,datetime
from math import isclose

from .contract import ROOT,digest
from .v76_ads import atomically,sealed_scope
from .v76_qualification import checked_asset
from .v82_provenance import timing
from .v84_verify import REGISTRY,table
from .v86_verify import run as verify_v86
from .v87_acquire import OUT,load,private

PHASE='v8_7_industrial_identifiability_and_chennai_coverage'


def run():
    before=verify_v86()
    idx=load(REGISTRY)
    origins=('v8_6_clock_aligned_industrial_and_two_orbit_operator','v8_6_second_overpass_time_note')
    sealed={}
    for key in origins:
        sealed.update(idx[key]['artifacts_sha256'])
    for path,expected in sealed.items():
        if digest(ROOT/path)!=expected:
            raise ValueError('V8.6 seal changed: '+path)
    scope,pin=sealed_scope(OUT/'V87_SOURCES_SCOPE.json')
    stages={}
    all_receipts={}
    first,last=[],[]
    for stage in ('satellite','monitors','weather','profile','profile_lower'):
        stage_scope,hash_=sealed_scope(OUT/f'V87_{stage.upper()}_SCOPE.json') if stage.startswith('profile') else (scope,pin)
        log=load(OUT/f'V87_{stage.upper()}_LEDGER.json')
        stats=timing(log)
        if (stats['attempts']>stage_scope['request_limit_by_track'][stage] or
                stats['received_bytes']>stage_scope.get(f'{stage}_budget_max_bytes',1500000) or
                stats['span_seconds']>stage_scope['max_wall_seconds'] or
                any(r['pin']!=hash_ or r['end'] is None or 'openaq' in r['host'] for r in log)):
            raise ValueError('Registered source budget exceeded')
        first.append(stats['first_start_utc'])
        last.append(stats['last_end_utc'])
        stages[stage]=stats
        all_receipts.update({r['purpose'].casefold():r for r in log})
    core=sum(stages[s]['received_bytes'] for s in ('satellite','monitors','weather'))
    if core>scope['max_received_bytes'] or sum(stages[s]['attempts'] for s in ('satellite','monitors','weather'))>scope['total_attempt_limit']:
        raise ValueError('Joint source scope exceeded')
    proofs=list(OUT.glob('*_RECEIPT.json'))
    if len(proofs)!=len(all_receipts):
        raise ValueError('Incomplete receipt crosswalk')
    hashes=0
    for p in proofs:
        obj=load(p)
        actual=all_receipts[p.stem.removeprefix('V87_').removesuffix('_RECEIPT').casefold()]
        if (obj['code'],obj['bytes'],obj['scope_sha256'])!=(actual['status'],actual['bytes'],actual['pin']):
            raise ValueError('Acquisition receipt differs')
        if 'file' in obj:
            checked_asset(private(),obj)
            hashes+=1
    meta=load(OUT/'V87_CHENNAI_COVERAGE_VERIFICATION.json')
    windows=table(OUT/'V87_CHENNAI_96H_INVENTORY.csv')
    for gas,data in meta['model_origin_coverage'].items():
        rows=[r for r in windows if r['gas']==gas]
        if (len(rows)!=data['disjoint_windows'] or any(a['end']>b['issue'] for a,b in zip(rows,rows[1:]))
                or sum(r['geometry_advertisement_ceiling']=='True' for r in rows)!=data['metadata_ceiling']
                or any(r['forecast_scored']!='False' for r in rows)):
            raise ValueError('Forecast coverage inventory cannot be reproduced')
    collector=load(OUT/'V87_COLLECTOR_INTEGRITY.json')
    snapshot=load(OUT/'V87_COLLECTOR_SNAPSHOT.json')
    if (collector['as_of_utc']!=snapshot['as_of_utc'] or collector['unique_admitted_intervals']!=snapshot['distinct_eligible_quarter_ends']
            or collector['maximum_additional_get_reservations']!=337-snapshot['claims'] or collector['no_extra_requests']
            or collector['restricted_values_exported'] or snapshot['value_file_digest_mismatches']):
        raise ValueError('Collector custody summary differs')
    industrial=load(OUT/'V87_INDUSTRIAL_SUPPORT_VERIFICATION.json')
    for cluster,item in industrial['by_cluster'].items():
        pairs=[r for r in table(OUT/'V87_SO2_CONTRAST_SUPPORT.csv') if r['cluster']==cluster]
        if len(pairs)!=item['matched_hours'] or len({r['local_day'] for r in pairs})!=item['matched_days']:
            raise ValueError('Industrial support counts differ')
    for row in table(OUT/'V87_OPERATOR_INFORMATION_VALUES.csv'):
        change=100*(float(row['common_definition_weighted_mol_m2'])/float(row['common_definition_raw_mol_m2'])-1)
        if not isclose(change,float(row['sensitivity_delta_percent']),abs_tol=1e-12):
            raise ValueError('Operator sensitivity does not reconcile')
    return dict(predecessor_artifact_entries=before['predecessor_seal_entries']+len(sealed),
                independent_protocol_sha256=before['independent_protocol_sha256'],
                independent_bundle_sha256=before['independent_bundle_sha256'],v5_2_seals=before['v5_2_seals'],
                total_requests=sum(s['attempts'] for s in stages.values()),received_bytes=sum(s['received_bytes'] for s in stages.values()),
                failed_or_capped_responses=sum(s['failed_http'] for s in stages.values()),body_hashes=hashes,
                acquisition_span_seconds=(datetime.fromisoformat(max(last))-datetime.fromisoformat(min(first))).total_seconds(),
                scope_stages=stages,openAQ_requests_added=0,protected_targets_accessed=False,fits=0,forecasts_scored=0,
                inventory_native_qa_and_pressure_unverified=True,verified_utc=datetime.now(UTC).isoformat())


def register():
    proof_path=OUT/'V87_VERIFICATION.json'
    if not proof_path.exists():
        atomically(proof_path,run())
    summary=OUT/'outputs/metrics/data_audit.json'
    log=OUT/'outputs/logs/data_audit.md'
    for p in (log,summary):
        p.parent.mkdir(parents=True,exist_ok=True)
    atomically(summary,dict(industrial=load(OUT/'V87_INDUSTRIAL_SUPPORT_VERIFICATION.json'),
                            chennai=load(OUT/'V87_CHENNAI_COVERAGE_VERIFICATION.json')))
    log.write_text('# V8.7 data audit\n\n[Measured evidence and qualification gates](../../V87_RESEARCH_DECISION.md)\n',encoding='utf-8')
    files=list(OUT.rglob('*'))+list((ROOT/'V3_EXPORT_PIPELINE').glob('v87_*'))
    files.extend((ROOT/'V3_EXPORT_PIPELINE/tests').glob('test_v87_*.py'))
    files.append(ROOT/'docs/adr/046_v87_extent_gates_and_contrast_identifiability.md')
    manifest={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files) if p.is_file()}
    idx=load(REGISTRY)
    record=dict(directory=OUT.relative_to(ROOT).as_posix(),
                status='TWO_NATIVE_STACK_HEIGHT_CASES_AND_ANNUAL_GEOMETRY_INVENTORY_NO_FORECAST_SCORING',
                artifact_scope='PUBLIC_METADATA_DERIVED_PHYSICAL_DIAGNOSTICS_AND_COLLECTOR_AGGREGATES',
                artifacts_sha256=manifest,extra_openaq_requests=0,fits=0,protected_targets_accessed=False)
    if PHASE in idx and idx[PHASE]!=record:
        raise ValueError('Previously registered evidence has changed')
    if PHASE not in idx:
        idx[PHASE]=record
        atomically(REGISTRY,idx)
    return len(manifest)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--register',action='store_true')
    print({'sealed_artifacts':register()} if cli.parse_args().register else run())
