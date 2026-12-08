"""Reconcile native-overpass qualification and protect the registered research boundaries."""

import argparse
from datetime import datetime

from .contract import ROOT,digest
from .v76_ads import atomically,sealed_scope
from .v76_qualification import checked_asset
from .v82_provenance import timing
from .v84_verify import REGISTRY,table
from .v87_verify import PHASE as V87,run as verify_previous
from .v88_operator import preferred_scene
from .v88_scope import OUT,PROTO,SCOPE,private

PHASE='v8_8_chennai_native_first_day_qualification'


def load(p):
    import json
    return json.loads(p.read_bytes())


def run():
    before=verify_previous()
    earlier=load(REGISTRY)[V87]['artifacts_sha256']
    for p,wanted in earlier.items():
        if digest(ROOT/p)!=wanted:
            raise ValueError('Frozen V8.7 artefact differs: '+p)
    protocol,rule=sealed_scope(PROTO)
    scope,pin=sealed_scope(SCOPE)
    if rule!=scope['protocol_sha256'] or scope['target_arrays_authorized']:
        raise ValueError('Qualification cannot decode concentrations')
    dates=[r['day'] for r in scope['initial'] if r['gas']=='NO2']
    if (len(set(dates))!=6 or any(x[:4]!='2023' or x in protocol['sample_policy']['excluded_dates'] for x in dates)
            or len({tuple(r['bin']) for r in scope['initial'] if r['gas']=='NO2'})!=6):
        raise ValueError('The frozen six seasonal origins differ')
    n_bodies,stages=0,{}
    for case in scope['initial']:
        label=f'{case["gas"]}_{case["asset"]["orbit"]}'
        rows=load(OUT/f'V88_{label}_RANGE_LEDGER.json')
        summary=timing(rows)
        limits=scope['resource_limits']
        if (summary['attempts']>limits['per_scene_requests'] or summary['received_bytes']>limits['per_scene_bytes']
                or summary['span_seconds']>limits['per_scene_wall_seconds'] or
                any(x['pin']!=pin or x['end'] is None or x['host']!='meeo-s5p.s3.eu-central-1.amazonaws.com' for x in rows)):
            raise ValueError('Registered native source or budget differs')
        stages[label]=summary
        directory=private()/label
        for row in rows:
            receipt=load(directory/f'{row["purpose"]}.json')
            if (receipt['scope_sha256'],receipt['code'],receipt['bytes'])!=(pin,row['status'],row['bytes']):
                raise ValueError('Native ledger and immutable receipt differ')
            if 'file' in receipt:
                checked_asset(directory,receipt)
                n_bodies+=1
        evidence=preferred_scene(case['gas'],case['asset']['orbit'])
        if (evidence['target_variables_read'] or evidence['scope_sha256']!=pin or evidence['day']!=case['day']):
            raise ValueError('Unregistered native outcome or scope')
    ads=load(OUT/'V88_ADS_LEDGER.json')
    ads_time=timing(ads)
    limits=scope['resource_limits']
    if (ads_time['attempts']>limits['ads_max_total_requests'] or ads_time['received_bytes']>limits['ads_max_transfer_bytes']
            or ads_time['span_seconds']>limits['ads_max_wall_seconds'] or any(r['pin']!=pin or r['end'] is None for r in ads)
            or sum(r['method']=='POST' for r in ads)>limits['ads_jobs']):
        raise ValueError('ADS request scope or capacity differs')
    for kind in ('PROFILE','SURFACE'):
        asset=OUT/f'V88_ADS_{kind}_RECEIPT.json'
        if asset.exists():
            info=load(asset)
            if 'file' in info:
                checked_asset(private(),info)
                n_bodies+=1
    extra=OUT/'V88_KERNEL_RECOVERY_LEDGER.json'
    if extra.exists():
        recovery,recovery_pin=sealed_scope(OUT/'V88_KERNEL_RECOVERY_SCOPE.json')
        records=load(extra)
        cost=timing(records)
        if (cost['attempts']>recovery['total_attempt_limit'] or cost['received_bytes']>recovery['max_received_bytes']
                or cost['span_seconds']>recovery['max_wall_seconds']
                or any(row['pin']!=recovery_pin or row['end'] is None for row in records)):
            raise ValueError('Exact kernel recovery exceeded its separate budget')
        stages['NO2_28289_kernel_recovery']=cost
        cache=private()/'NO2_28289'
        for row in records:
            receipt=load(cache/f'{row["purpose"]}.json')
            if receipt['scope_sha256']!=recovery_pin or (receipt['code'],receipt['bytes'])!=(row['status'],row['bytes']):
                raise ValueError('Exact kernel recovery source receipt differs')
            checked_asset(cache,receipt)
            n_bodies+=1
    audit=load(OUT/'V88_OVERPASS_QUALIFICATION.json')
    supports=table(OUT/'V88_NATIVE_ORIGIN_SUPPORT.csv')
    if (len(supports)!=len(scope['initial']) or audit['native_concentrations_decoded'] or audit['fit_count'] or
            audit['forecast_scores'] or
            sum(r['gas']=='NO2' and r['origin_qualified']=='True' for r in supports)!=audit['qualified_no2_origins']):
        raise ValueError('Invalid context or support claims')
    collector=load(OUT/'V87_COLLECTOR_INTEGRITY.json')
    status=load(OUT/'V87_COLLECTOR_SNAPSHOT.json')
    if (collector['as_of_utc']!=status['as_of_utc'] or collector['no_extra_requests'] or
            collector['restricted_values_exported'] or status['value_file_digest_mismatches'] or
            not {0,1}<=set(status['closed_slots_without_receipt'])):
        raise ValueError('Collector read-only boundary or initial gaps differ')
    all_stats=[ads_time,*stages.values()]
    first=min(datetime.fromisoformat(s['first_start_utc']) for s in all_stats if s['attempts'])
    last=max(datetime.fromisoformat(s['last_end_utc']) for s in all_stats if s['attempts'])
    return dict(native_bounded_stages=stages,ads_bounded_stage=ads_time,
                source_requests=sum(x['attempts'] for x in all_stats),received_bytes=sum(x['received_bytes'] for x in all_stats),
                source_failures=sum(x['failed_http'] for x in all_stats),verified_source_body_hashes=n_bodies,
                source_acquisition_span_seconds=(last-first).total_seconds(),
                predecessor_artifact_entries=before['predecessor_artifact_entries']+len(earlier),
                independent_bundle_sha256=before['independent_bundle_sha256'],
                independent_protocol_sha256=before['independent_protocol_sha256'],v5_2_seals=before['v5_2_seals'],
                collector_extra_openaq_requests=0,restricted_values_exported=0,protected_targets_accessed=False,
                overpass_status=audit)


def register():
    final=OUT/'V88_VERIFICATION.json'
    if not final.exists():
        atomically(final,run())
    audit=OUT/'outputs/metrics/data_audit.json'
    notes=OUT/'outputs/logs/data_audit.md'
    for p in (audit,notes):
        p.parent.mkdir(exist_ok=True,parents=True)
    atomically(audit,dict(scope_sha256=digest(SCOPE),operator=load(OUT/'V88_OVERPASS_QUALIFICATION.json'),
                          sources=table(OUT/'V88_NATIVE_ORIGIN_SUPPORT.csv')))
    notes.write_text('# V8.8 source audit\n\n[Measured qualification and decisions](../../V88_RESEARCH_DECISION.md)\n',encoding='utf-8')
    files=list(OUT.rglob('*'))+list((ROOT/'V3_EXPORT_PIPELINE').glob('v88_*'))
    files.extend((ROOT/'V3_EXPORT_PIPELINE/tests').glob('test_v88_*.py'))
    files.append(ROOT/'docs/adr/047_v88_origin_first_observation_space_gate.md')
    artifacts={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files) if p.is_file() and not p.name.endswith('.part')}
    registry=load(REGISTRY)
    record=dict(directory=OUT.relative_to(ROOT).as_posix(),status='NATIVE_OVERPASS_QUALIFICATION_WITHOUT_SCORING',
                artifacts_sha256=artifacts,protected_target_access=False,openaq_requests=0,
                source_verified=True,forecast_scores=0)
    if PHASE in registry and registry[PHASE]!=record:
        raise ValueError('V8.8 predecessor seal differs')
    if PHASE not in registry:
        registry[PHASE]=record
        atomically(REGISTRY,registry)
    return len(artifacts)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--register',action='store_true')
    print({'sealed_artifacts':register()} if cli.parse_args().register else run())
