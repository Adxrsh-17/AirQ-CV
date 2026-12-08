"""Verify V8.9 source stages, native support and preserved predecessor evidence."""

import argparse

from .contract import ROOT,digest
from .v76_ads import atomically,sealed_scope
from .v76_qualification import checked_asset
from .v82_provenance import timing
from .v84_verify import REGISTRY,table
from .v88_verify import PHASE as V88,run as previous
from .v89_ads import OUT,load,private
from .v89_native import PLAN,load_surface

PHASE='v8_9_pressure_first_native_recovery_and_cost_audit'


def run():
    prev=previous()
    idx=load(REGISTRY)
    frozen=idx[V88]['artifacts_sha256']
    for rel,wanted in frozen.items():
        if digest(ROOT/rel)!=wanted:
            raise ValueError('V8.8 artifact changed: '+rel)
    schema,pin=sealed_scope(PLAN)
    stages={}
    all_ads=[]
    for stage,scope_key in (('ADS','ADS_SCOPE'),('PRESSURE_FIRST','PRESSURE_FIRST_SCOPE'),
                            ('ALTERNATIVE','ALTERNATIVE_SCOPE')):
        s,key=sealed_scope(OUT/f'V89_{scope_key}.json')
        rows=load(OUT/f'V89_{stage}_LEDGER.json')
        proof=timing(rows)
        if (proof['attempts']>s['total_attempt_limit'] or proof['received_bytes']>s['max_received_bytes']
                or proof['span_seconds']>s['max_wall_seconds'] or any(r['pin']!=key or not r['end'] for r in rows)):
            raise ValueError('Sealed recovery/metadata resource limits differ')
        if stage!='ALTERNATIVE':
            all_ads.extend(rows)
        stages[stage]=proof
    posts=[r for r in all_ads if r['method']=='POST']
    if len(posts)!=1 or posts[0]['track']!='surface':
        raise ValueError('Original job was duplicated or the surface request differs')
    a=load(OUT/'V89_ADS_PROFILE_RECEIPT.json')
    b=load(OUT/'V89_ADS_FINAL_PROFILE_RECEIPT.json')
    if a['job_id_sha256']!=b['job_id_sha256']:
        raise ValueError('Original profile handle changed')
    native_files={r:load(OUT/f'V89_NATIVE_{r}_SCREEN_LEDGER.json') for r in schema['orbits']}
    retained=0
    for label in schema['orbits']:
        for mode in ('SCREEN','ANCILLARY'):
            p=OUT/f'V89_NATIVE_{label}_{mode}_LEDGER.json'
            if not p.exists():
                continue
            rows=load(p)
            proof=timing(rows) if rows else dict(attempts=0,received_bytes=0,span_seconds=0.,failed_http=0)
            if (proof['attempts']>schema[f'max_native_{mode.lower()}_gets_per_orbit']
                    or proof['received_bytes']>schema[f'max_native_{mode.lower()}_bytes_per_orbit']
                    or proof['span_seconds']>schema['max_native_wall_seconds_per_stage']
                    or any(r['pin']!=pin or not r['end'] or r['host']!='meeo-s5p.s3.eu-central-1.amazonaws.com' for r in rows)):
                raise ValueError('Exact native stage exceeds bounds')
            stages[label+'_'+mode]=proof
            cache=private()/f'NO2_{label}'
            for row in rows:
                note=load(cache/f'{row["purpose"]}.json')
                if (note['code'],note['bytes'],note['scope_sha256'])!=(row['status'],row['bytes'],pin):
                    raise ValueError('Native ancillary source hash mismatch')
                if 'file' in note:
                    checked_asset(cache,note)
                    retained+=1
    vals,_,coords,_=load_surface()
    forecast_fields=dict(messages=len(vals),origins=len({k[0] for k in vals}),leads=sorted({k[1] for k in vals}),
                         grid_points=len(coords),
                         surface_pressure_messages=sum(k[2]=='sp' for k in vals))
    if forecast_fields['origins']!=4 or forecast_fields['surface_pressure_messages']!=8 or forecast_fields['leads']!=[18,21]:
        raise ValueError('Recovered predictor slice support differs')
    pressure=load(OUT/'V89_PHYSICAL_QUALIFICATION.json')
    table_rows=table(OUT/'V89_SURFACE_PRESSURE_CLEARANCE.csv')
    full=[r for r in table_rows if r['status']=='FULL_PRESSURE_DOMAIN']
    for gas,n in pressure['pressure_domain_screen_only']['full_domain_by_gas'].items():
        if n!=sum(r['gas']==gas for r in full):
            raise ValueError('Clearance counts do not reconcile')
    if len(table_rows)!=pressure['pressure_domain_screen_only']['rows'] or pressure['concentration_arrays_read'] or pressure['fits'] or pressure['forecast_scores']:
        raise ValueError('Unadmitted model or target access')
    collector=load(OUT/'V89_SLOT12_CLOCK_INVESTIGATION.json')
    digest_receipts=load(OUT/'V87_COLLECTOR_SNAPSHOT.json')
    if (collector['extra_requests'] or collector['scheduler_changes'] or collector['http_attempted']
          or collector['failed_guard']!='CLOCK_CHECK_RETURNED_NONE' or digest_receipts['value_file_digest_mismatches']
          or not {0,1}<=set(digest_receipts['closed_slots_without_receipt'])):
        raise ValueError('Read-only collector boundaries differ')
    return dict(verified_predecessor_entries=prev['predecessor_artifact_entries']+len(frozen),v5_2_seals=prev['v5_2_seals'],
                independent_bundle_sha256=prev['independent_bundle_sha256'],independent_protocol_sha256=prev['independent_protocol_sha256'],
                original_profile_id_digest_verified=True,profile_posts=0,first_surface_submissions=len(posts),
                recovered_forecast_headers=forecast_fields,request_stages=stages,
                requests=sum(p['attempts'] for p in stages.values()),received_bytes=sum(p['received_bytes'] for p in stages.values()),
                satellite_qa_screen_GETs=sum(len(x) for x in native_files.values()),native_source_body_hashes=retained,
                physical_status=pressure,protected_target_access=False,extra_openaq_requests=0,fitting=0,scoring=0)


def register():
    result=OUT/'V89_VERIFICATION.json'
    if not result.exists():
        atomically(result,run())
    metrics=OUT/'outputs/metrics/data_audit.json'
    notes=OUT/'outputs/logs/data_audit.md'
    for item in (metrics,notes):
        item.parent.mkdir(exist_ok=True,parents=True)
    atomically(metrics,dict(project=load(result),qa=load(OUT/'V89_NATIVE_QA_SCREEN.json'),
                          cost=load(OUT/'V89_V88_COST_VERIFICATION.json')))
    notes.write_text('# V8.9 measured audit\n\n[Physical and source decisions](../../V89_RESEARCH_DECISION.md)\n',encoding='utf-8')
    files=list(OUT.rglob('*'))+list((ROOT/'V3_EXPORT_PIPELINE').glob('v89_*'))
    files+=list((ROOT/'V3_EXPORT_PIPELINE/tests').glob('test_v89_*.py'))
    files.append(ROOT/'docs/adr/048_v89_cache_first_satellite_qualification.md')
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files) if p.is_file() and p.name!='V89_REVIEW_VERIFICATION.json'}
    index=load(REGISTRY)
    entry=dict(status='THREE_NO2_PRESSURE_DOMAIN_DATES_COMPLETE_OPERATOR_PENDING_ORIGINAL_ADS_PROFILE',
               directory=OUT.relative_to(ROOT).as_posix(),artifacts_sha256=hashes,openaq_requests=0,scoring=0,protected_target_access=False)
    if PHASE in index and index[PHASE]!=entry:
        raise ValueError('V8.9 seal differs')
    if PHASE not in index:
        index[PHASE]=entry
        atomically(REGISTRY,index)
    return len(hashes)


if __name__=='__main__':
    c=argparse.ArgumentParser()
    c.add_argument('--register',action='store_true')
    print({'sealed_files':register()} if c.parse_args().register else run())
