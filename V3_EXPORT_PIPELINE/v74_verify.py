"""Verify the V7.4 measurement evidence and frozen predecessor manifests."""

from collections import Counter
import csv
import json
from time import perf_counter

from .contract import ROOT, digest
from .v6_surface_pilot import write_json
from .v6_uk_verify import ancestors
from .v70_prospective import confirmation
from .v74_cadence import OUT, private_dir, qualification_protocol


def records(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def predecessor_hashes():
    pre=ancestors()
    registry=json.loads((ROOT/'V3A_EXPERIMENT_REGISTRY.json').read_bytes())
    count=0
    for name,entry in registry.items():
        if name.startswith(('v6_3_','v6_4_','v6_5_','v6_6_','v6_7_','v6_8_','v6_9_','v7_0_','v7_1_','v7_2_','v7_3_')):
            for path,want in entry.get('artifacts_sha256',{}).items():
                if digest(ROOT/path)!=want:
                    raise ValueError(f'Frozen predecessor SHA-256 differs: {path}')
                count+=1
    return dict(**pre,additional_v63_to_v73=count,total=sum(pre.values())+count)


def run():
    t0=perf_counter()
    qualification_protocol()
    path=OUT/'V74_MEASUREMENT_INTEGRITY_AUDIT.csv'
    audit=records(path)
    execution=json.loads((OUT/'V74_MEASUREMENT_AUDIT_EXECUTION.json').read_bytes())
    keyset={tuple(r[x] for x in ('source','station','sensor','pollutant','year')) for r in audit}
    if not len(keyset)==len(audit)==execution['rows'] or digest(path)!=execution['audit_sha256']:
        raise ValueError('Cadence evidence inventory differs')
    states=Counter(r['cadence_gate'] for r in audit)
    if states!=execution['outcomes']:
        raise ValueError('Cadence outcomes differ')
    prior=ROOT/'experiments/AIRQ_ASTRA_V7_3_NATIVE_STATE_20261204/V73_SOURCE_CADENCE_AUDIT.csv'
    counts={(r['site'],r['year'],r['first_quarter_end_utc_minute']):(int(r['complete_groups']),int(r['constant_groups']))
            for r in records(prior)}
    n=0
    for r in audit:
        if r['source']=='CPCB_CCR' and r['pollutant']=='PM2.5':
            for phase,value in json.loads(r['phase_groups']).items():
                if (value['n'],value['constant'])!=counts[r['station'],r['year'],phase]:
                    raise ValueError('PM2.5 contrast differs from preserved V7.3 phase record')
                n+=1
    private=private_dir()
    request=json.loads((OUT/'V74_ATMOSUD_CSV_PROBE.json').read_bytes())
    meta=json.loads((OUT/'V74_ATMOSUD_REFERENCE_PROBE.json').read_bytes())['objects'][0]
    csvpath=private/'AtmoSud2025_measurements.csv'
    if (digest(csvpath)!=request['sha256'] or digest(private/'AtmoSud2025_metadata.json')!=meta['sha256']):
        raise ValueError('Independent reference files differ')
    # Directly check count, exact equality and source status in provider order.
    with csvpath.open(encoding='utf-8-sig',newline='') as stream:
        reference=list(csv.DictReader(stream,delimiter=';'))
    nums=[float(r['valeur']) for r in reference]
    windows=sum(len(set(nums[i:i+4]))==1 for i in range(len(nums)-3))
    sample,=[x for x in audit if x['source']=='ATMOSUD_REGULATORY']
    if len(nums)!=int(sample['numeric_unique_times']) or windows or any(r['validation']!='validée' for r in reference):
        raise ValueError('External validated reference summary differs')
    preservation=predecessor_hashes()
    conf,_,seal=confirmation()
    staged=json.loads((OUT/'V74_SCHEDULER_AND_GOVERNANCE_VERIFICATION.json').read_bytes())
    if len(staged['tasks'])!=4 or staged['current_claims'] or staged['openaq_requests_from_this_check']!=0:
        raise ValueError('Collection readiness receipt differs')
    result=dict(audit_rows=len(audit),outcomes=states,independently_matched_cpcb_pm25_phase_counts=n,
                external_reference_validated_rows=len(reference),external_reference_constant_windows=windows,
                retained_external_reference_bytes=request['bytes']+meta['bytes'],
                preserve=preservation,interval_protocol_sha256=seal,interval_bundle_sha256=conf['bundle_sha256'],
                collection_verified_read_only=True,openaq_gets=0,model_fit_or_scoring=False,
                protected_targets_accessed=False,verification_seconds=perf_counter()-t0)
    f=OUT/'V74_VERIFICATION.json'
    if f.exists():
        saved=json.loads(f.read_bytes())
        saved['verification_seconds']=result['verification_seconds']
        if saved!=result:
            raise ValueError('Verification differs from sealed prior check')
    else:
        write_json(f,result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    run()
