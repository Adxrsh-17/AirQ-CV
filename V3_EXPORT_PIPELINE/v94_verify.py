"""Verify V9.4 evidence, inherited seals, delivery arithmetic, and no-execution gates."""

from .contract import ROOT,digest
from .v71_review import verify_zip
from .v76_ads import atomically,sealed_scope
from .v84_verify import REGISTRY,table
from .v90_ads import load
from .v91_kernel import OUT as V91
from .v93_forecast import OUT as V93
from .v93_review import ARCHIVE
from .v93_verify import PHASE as P93,check as previous
from .v94_delivery import OUT,PROPOSAL,SCOPE
from .v94_synthesis import latest

PHASE='v9_4_information_delivery_and_stopping'


def check():
    earlier=previous()
    registry=load(REGISTRY)
    prior=registry[P93]
    manifest=V93/'V93_ARTIFACT_MANIFEST.json'
    if digest(manifest)!=prior['manifest_sha256'] or load(manifest)!=prior['artifacts_sha256']:
        raise ValueError('V9.3 manifest differs')
    for relative,pin in prior['artifacts_sha256'].items():
        if digest(ROOT/relative)!=pin:
            raise ValueError('V9.3 predecessor differs: '+relative)
    review=registry[P93+'_review']
    archive=ROOT/ARCHIVE
    proof=V93/'V93_REVIEW_VERIFICATION.json'
    if digest(archive)!=review['sha256'] or digest(proof)!=review['receipt_sha256']:
        raise ValueError('V9.3 independent package hash differs')
    archived_files = len(verify_zip(archive))
    if archived_files != load(proof)['files_sha256']:
        raise ValueError('Independent review package contents differ')
    old,old_pin=sealed_scope(V93/'V93_DIRECT_DELIVERY_PROPOSAL.json')
    new,new_pin=sealed_scope(PROPOSAL)
    _,native=sealed_scope(V91/'V91_NATIVE_KERNEL_SUPPLEMENT_PROPOSAL.json')
    _,scope=sealed_scope(SCOPE)
    delivery=load(OUT/'V94_DELIVERY_DECISION.json')
    evidence=load(OUT/'V94_EVIDENCE_RECEIPT.json')
    gate=load(OUT/'V94_CACHE_FIT_GATE.json')
    collector=load(OUT/'V94_COLLECTOR.json')
    if ((old_pin,new_pin,scope)!=(delivery['original_proposal_sha256'],delivery['triage_proposal_sha256'],delivery['scope_sha256'])
            or evidence['scope_sha256']!=scope or new['original_v93_proposal_sha256']!=old_pin
            or native!=load(V93/'V93_AVAILABILITY_VERIFICATION.json')['chennai_native_sha256']):
        raise ValueError('Preserved proposal chain differs')
    if (any(gate[k] for k in ('new_provider_measurement_payloads','fits','scores','protected_reads'))
            or any(collector[k] for k in ('hash_mismatches','additional_gets','collector_changes','restricted_values_exported'))
            or delivery['research_acquisition_gets']):
        raise ValueError('Scope boundaries exceeded')
    if (collector['remaining_reservations']+collector['reservations']!=337
            or collector['unissued_slots']+collector['issued_slots']!=336 or
            not {0,1}<=set(collector['missing_slots']) or 12 not in collector['failed_slots']):
        raise ValueError('Original slot and request history differs')
    rows=table(OUT/'V94_CROSS_POLLUTANT_EVIDENCE.csv')
    axes={(r['species'],r['target_kind'],r['unit'],r['horizon'],r['horizon_unit']) for r in rows}
    if len(rows)!=evidence['numerical_rows'] or len(axes)!=evidence['separate_pollutant_target_horizon_keys']:
        raise ValueError('Evidence count differs from measured scope')
    if any(not (ROOT/r['artifact']).is_file() for r in rows):
        raise ValueError('A cited authoritative metric file is absent')
    append=latest()
    for saved,replayed in zip(rows[-len(append):],append,strict=True):
        if any(saved[k]!=str(v) for k,v in replayed.items()):
            raise ValueError('Latest measured result crosswalk differs')
    proposed=new['triage']
    plan=delivery['options'][2]
    if (plan['max_gets']!=proposed['max_gets'] or plan['max_gets']!=1+proposed['days']*24*60//proposed['poll_minutes']
            or plan['body_ceiling_bytes']!=proposed['max_gets']*proposed['max_body_bytes']
            or old['budget']['max_gets_total']!=delivery['options'][0]['max_gets']):
        raise ValueError('Direct-feed ceiling arithmetic differs')
    return dict(predecessor_entries_verified=earlier['predecessor_entries']+len(prior['artifacts_sha256']),
                original_v5_2_seals=earlier['frozen_v5_2_seals'],protected_protocol_sha256=earlier['protected_protocol_sha256'],
                v93_review_verified_files=archived_files,original_proposal_sha256=old_pin,
                unscheduled_triage_sha256=new_pin,deferred_chennai_sha256=native,
                synthesis_rows_verified=len(rows),latest_crosswalk_rows_reconciled=len(append),
                pathway_rows=len(table(OUT/'V94_RESEARCH_PATHWAYS.csv')),fits=0,scores=0,research_data_gets=0,
                protected_reads=0,extra_openaq_gets=0,communications_dispatched=0)


def register():
    atomically(OUT/'V94_VERIFICATION.json',check())
    sources=[p for p in OUT.rglob('*') if p.is_file() and p.name!='V94_ARTIFACT_MANIFEST.json']
    sources.extend((ROOT/'V3_EXPORT_PIPELINE').glob('v94_*.py'))
    sources.extend((ROOT/'V3_EXPORT_PIPELINE/tests').glob('test_v94_*.py'))
    appendix=OUT/'V94_ARTIFACT_MANIFEST.json'
    pins={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(sources)}
    atomically(appendix,pins)
    registry=load(REGISTRY)
    record=dict(status='NO_MODEL_FIT_ADMITTED_CUSTODIAN_RECEIPT_PILOT_PROPOSED',
                directory=OUT.relative_to(ROOT).as_posix(),artifacts_sha256=pins,manifest_sha256=digest(appendix))
    if PHASE in registry and registry[PHASE]!=record:
        raise ValueError('V9.4 immutable entry differs')
    if PHASE not in registry:
        registry[PHASE]=record
        atomically(REGISTRY,registry)
    return len(pins)


if __name__=='__main__':
    import sys
    print(register() if '--register' in sys.argv else check())
