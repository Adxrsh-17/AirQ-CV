"""Read-only verification of V8.3 metrics, paid-down budgets, and frozen evidence."""

from collections import defaultdict
import argparse
import csv
from datetime import datetime
import json
from math import isclose, sqrt
from statistics import mean
from time import perf_counter

from .contract import ROOT, digest
from .v76_ads import atomically, sealed_scope
from .v76_qualification import checked_asset
from .v81_acquire import OUT as V81
from .v81_verify import verify_prior
from .v82_provenance import timing
from .v71_review import verify_zip
from .v83_acquire import OUT, private


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def table(path):
    with path.open(newline='',encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def check_ledgers():
    stages={
        'point':('PHASE_ACQUISITION','POINT_RECOVERY'),
        'availability':('INFORMATION_SCOPE','OPERATION_VINTAGE'),
        'chennai':('CHENNAI_SCOPE','CHENNAI'),
    }
    summary={}
    prefix_pairs=(('POINT_REQUEST','POINT_RECOVERY'),('INFORMATION','OPERATION_VINTAGE'),
                  ('OPERATION_RECOVERY','OPERATION_VINTAGE'))
    for earlier,final in prefix_pairs:
        old=load(OUT/f'V83_{earlier}_LEDGER.json')
        complete=load(OUT/f'V83_{final}_LEDGER.json')
        if old!=complete[:len(old)]:
            raise ValueError('Original acquisition prefix differs')
    for key,(scope_name,ledger_name) in stages.items():
        scope,pin=sealed_scope(OUT/f'V83_{scope_name}.json')
        raw=load(OUT/f'V83_{ledger_name}_LEDGER.json')
        measured=timing(raw)
        if (measured['attempts']>scope['total_attempt_limit'] or measured['received_bytes']>scope['max_received_bytes']
                or measured['span_seconds']>scope['max_wall_seconds'] or any(r['pin']!=pin or r['end'] is None or
                    'openaq' in r['host'] for r in raw)):
            raise ValueError('Registered resources or scope breached')
        summary[key]=measured
    for note in OUT.glob('V83_*_RECEIPT.json'):
        item=load(note)
        if 'file' in item:
            checked_asset(private(),item)
    return summary


def check_metrics():
    matched_path=private()/'phase_recovered_matched.csv'
    receipt=load(OUT/'V83_PHASE_RECOVERED_VERIFICATION.json')
    if digest(matched_path)!=receipt['matched_sha256']:
        raise ValueError('Matched evidence checksum differs')
    matched=table(matched_path)
    phases=load(OUT/'V83_PHASE_RECOVERY.json')['periods']
    groups=defaultdict(list); seen=set()
    for row in matched:
        group=(row['panel'],row['fold'],row['holdout'])
        origin=row['issue']; lo,hi=phases[row['fold']]
        case=(*group,origin,row['site'])
        if case in seen or not lo<=origin<hi or row['holdout'] not in ('none',row['zone']):
            raise ValueError('Evaluation case or geography differs')
        seen.add(case)
        groups[group].append(row)
    values=table(OUT/'V83_PHASE_RECOVERED_METRICS.csv')
    for score in values:
        sample=groups[score['panel'],score['fold'],score['holdout']]
        m=score['method']
        sites=defaultdict(list)
        for r in sample:
            sites[r['site']].append((float(r['y']),float(r[m])))
        y=[float(r['y']) for r in sample]
        errors=[float(r[m])-float(r['y']) for r in sample]
        halfwidth=[float(r[m+'_half_width']) for r in sample]
        mse=mean(e*e for e in errors)
        center=mean(y)
        sst=sum((t-center)**2 for t in y)
        within_y=0; within_e=0
        for pairs in sites.values():
            observed=mean(t for t,_ in pairs); err=mean(p-t for t,p in pairs)
            within_y+=sum((t-observed)**2 for t,_ in pairs)
            within_e+=sum((p-t-err)**2 for t,p in pairs)
        skill=1-mse/mean((float(r['mos'])-float(r['y']))**2 for r in sample)
        expected={'n':len(sample),'sites':len(sites),'days':len({r['issue'] for r in sample}),
                  'mae':mean(map(abs,errors)),'rmse':sqrt(mse),'bias':mean(errors),
                  'pooled_r2':1-len(y)*mse/sst,'temporal_anomaly_r2':1-within_e/within_y,'skill_vs_mos':skill,
                  'interval_coverage':mean(abs(e)<=h for e,h in zip(errors,halfwidth,strict=True)),
                  'mean_interval_width':2*mean(halfwidth)}
        if any(not isclose(v,float(score[k]),abs_tol=1e-9) for k,v in expected.items()):
            raise ValueError('Independent metric calculation differs')
    intervals=table(OUT/'V83_PHASE_RECOVERED_UNCERTAINTY.csv')
    for r in intervals:
        sample=groups[r['panel'],r['fold'],'none']
        a,b=r['candidate'],r['control']
        sse=lambda m: sum((float(x[m])-float(x['y']))**2 for x in sample)
        point=1-sse(a)/sse(b)
        if (not isclose(point,float(r['mse_skill']),abs_tol=1e-9) or
                not float(r['lo'])<=point<=float(r['hi']) or int(r['draws'])!=100000):
            raise ValueError('Bootstrap point estimate or registered draw count differs')
    return dict(matched_rows=len(matched),metric_rows=len(values),verified_interval_points=len(intervals),
                interval_quantiles_recomputed=False)


def run():
    started=perf_counter()
    preservation=verify_prior()
    registry=load(ROOT/'V3A_EXPERIMENT_REGISTRY.json')
    for name,record in registry.items():
        if name.startswith(('v8_1_','v8_2_')):
            for path,want in record['artifacts_sha256'].items():
                if digest(ROOT/path)!=want:
                    raise ValueError('Frozen predecessor differs: '+path)
                preservation['all_predecessor_entries']+=1
    manifest=verify_zip(ROOT/'AIRQ_ASTRA_V82_INDEPENDENT_REVIEW.zip')
    prior=load(V81/'V81_READONLY_CAPTURE_VERIFICATION.json')
    current=load(OUT/'V83_READONLY_COLLECTOR_VERIFICATION.json')
    for field in ('tasks','authorized_protocol_sha256','sensor','budget_gets','budget_storage_bytes',
                  'current_claims','current_poll_receipts','current_final_exists','openaq_requests_from_this_check'):
        if prior[field]!=current[field]:
            raise ValueError('Read-only collection evidence differs')
    audit=dict(**preservation,**check_metrics(),stages=check_ledgers(),archive_hashes=len(manifest),
               v83_readonly_scheduler=True,independent_target_access=False,
               private_data_storage_bytes=sum(p.stat().st_size for p in private().iterdir() if p.is_file()),
               seconds=perf_counter()-started)
    receipt=OUT/'V83_VERIFICATION.json'
    if not receipt.exists():
        atomically(receipt,audit)
    return audit


def register():
    verification=load(OUT/'V83_VERIFICATION.json')
    proof=load(OUT/'V83_PHASE_RECOVERED_VERIFICATION.json')
    first=load(OUT/'V83_PHASE_VERIFICATION.json')
    if proof['state']!='SCORED_RETROSPECTIVE_DEVELOPMENT' or first['state']!='BLOCKED_MATCHED_SUPPORT':
        raise ValueError('Required success and preserved failure receipts are unavailable')
    log=(OUT/'V83_FINAL_TESTS.log').read_text(encoding='utf-8-sig')
    if '415 passed' not in log or verification['openaq_acquisition_attempts'] or verification['independent_target_access']:
        raise ValueError('V8.3 verification or test evidence differs')
    metrics=OUT/'outputs/metrics'
    logs=OUT/'outputs/logs'
    for directory in (metrics,logs):
        directory.mkdir(parents=True,exist_ok=True)
    audit=dict(no2_primary_state=first['state'],no2_supplement=proof,
               physical_sources=load(OUT/'V83_OPERATION_VINTAGE_VERIFICATION.json'),
               fresh_onset_support=table(OUT/'V83_ONSET_SUPPORT.csv'),
               chennai=load(OUT/'V83_CHENNAI_VERIFICATION.json'),signed_gas_values_retained=True,
               unit_no2='ug m-3',independent_access=False)
    atomically(metrics/'data_audit.json',audit)
    (logs/'data_audit.md').write_text(
        '# V8.3 data audit\n\n'
        'Input identities, clocks, source vintages, admitted masks and failures are documented in '
        '[the measured analysis](../../V83_RESULTS_AND_DECISION.md) and the '
        '[physical source audit](../../V83_PHYSICAL_AND_EVENT_AUDIT.md). '
        'The [machine-readable receipt](../metrics/data_audit.json) pins the qualification evidence.\n',
        encoding='utf-8')
    case='v8_3_source_qualification_and_no2_phase'
    index_path=ROOT/'V3A_EXPERIMENT_REGISTRY.json'
    registry=load(index_path)
    files=[p for p in OUT.rglob('*') if p.is_file() and not p.name.endswith('.part')]
    files.extend(ROOT/name for name in (
        'V3_EXPORT_PIPELINE/v83_acquire.py','V3_EXPORT_PIPELINE/v83_phase.py',
        'V3_EXPORT_PIPELINE/v83_sources.py','V3_EXPORT_PIPELINE/v83_verify.py',
        'V3_EXPORT_PIPELINE/tests/test_v83_phase.py','docs/adr/042_v83_source_qualification_and_no2_phase.md'))
    manifest={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files)}
    record=dict(status='COMPLETE_RETROSPECTIVE_NO_PROMOTIONS',directory=OUT.relative_to(ROOT).as_posix(),
                primary_support_failure_preserved=True,no2_matched_primary_cases=757,
                no2_metric_rows=verification['metric_rows'],distinct_pm25_onsets=2,
                industrial_source_clusters_qualified=0,co_local_background_regions_qualified=0,
                chennai_metadata_only=True,independent_targets_accessed=False,openaq_requests=0,
                predecessor_artifact_seals=verification['all_predecessor_entries'],artifacts_sha256=manifest)
    if case in registry:
        if registry[case]!=record:
            raise ValueError('A registered V8.3 artifact differs')
    else:
        registry[case]=record
        atomically(index_path,registry)
    return len(manifest)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--register',action='store_true')
    print(json.dumps({'registered_artifacts':register()} if parser.parse_args().register else run()))
