"""Independently reconcile V7.7 preservation, acquisition and aggregate metric receipts."""

from collections import defaultdict
import csv
from datetime import datetime
import json
from math import isclose
from pathlib import Path
import re

from .contract import ROOT, digest
from .v70_prospective import confirmation
from .v74_verify import predecessor_hashes
from .v76_ads import OUT as V76, atomically, sealed_scope
from .v76_qualification import checked_asset
from .v77_cams import OUT, private
from .v77_french_targets import published_hourly_crosswalk, quarter_label_reconciliation


def load(path):
    return json.loads(path.read_text('utf-8-sig'))


def previous_artifacts():
    pre=predecessor_hashes()
    registry=load(ROOT/'V3A_EXPERIMENT_REGISTRY.json')
    number=0
    for key,entry in registry.items():
        if key.startswith(('v7_4_','v7_5_','v7_6_')):
            for path,want in entry['artifacts_sha256'].items():
                if digest(ROOT/path)!=want:
                    raise ValueError(f'Previous registry digest differs: {path}')
                number+=1
    plan,_,seal=confirmation()
    return dict(v5_2_entries=pre['v5_2_release_hashes_verified'],
                all_predecessor_entries=pre['total']+number,independent_protocol_sha256=seal,
                independent_bundle_sha256=plan['bundle_sha256'])


def table(name):
    with (OUT/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def verify_aggregates():
    proof=load(OUT/'V77_FRENCH_BENCHMARK_VERIFICATION.json')
    support=table('V77_FRENCH_MATCHED_SUPPORT.csv')
    config,_=sealed_scope(OUT/'V77_FRANCE_RETROSPECTIVE_PROTOCOL.json')
    pinned=set(config['stations']['south']+config['stations']['north'])
    keys={(row['fold'],row['site'],int(row['lead_hours'])) for row in support}
    expected={(fold,site,lead) for fold in ('winter','summer')
              for site in pinned for lead in config['horizons_hours']}
    if len(support)!=len(keys) or keys!=expected or any(not 0<=int(r['matched'])<=int(r['scheduled']) for r in support):
        raise ValueError('Matches and registered station horizons disagree')
    required=config['minimum_matched_days_per_station_and_lead_for_each_fold']
    failures=[r for r in support if int(r['matched'])<required]
    if proof['matching_gate_pass']==bool(failures):
        raise ValueError('Matched panel gate disagrees with the case audit')
    if not proof['matching_gate_pass']:
        audit=load(OUT/'V77_FRENCH_SUPPORT_FAILURE_AUDIT.json')
        count=sum(int(r['matched']) for r in support)
        if failures!=audit['failing_station_lead_combinations'] or count!=audit['total_matched_combined']:
            raise ValueError('Archived coverage failure evidence differs')
        return dict(scored=False,state=proof['status'],matched_records=count,failed_cases=len(failures),
                    unique_cycles_with_all_four_members=audit['cycle_days_with_all_four_members'])
    metrics=table('V77_FRENCH_BENCHMARK_RESULTS.csv')
    intervals=table('V77_FRENCH_BENCHMARK_UNCERTAINTY.csv')
    if len(metrics)!=proof['results_rows'] or len(intervals)!=proof['uncertainty_rows']:
        raise ValueError('Results or uncertainty row count differs')
    keys=[tuple(row[k] for k in ('fold','lead_hours','group','panel','method')) for row in metrics]
    if len(set(keys))!=len(keys):
        raise ValueError('Duplicate results')
    counts={(r['fold'],r['lead_hours'],r['site']):int(r['matched']) for r in support}
    grouped=defaultdict(dict)
    for row in metrics:
        if row['panel']=='external_and_climatology':
            grouped[row['fold'],row['lead_hours'],row['method']][row['group']]=row
    skill_check=defaultdict(dict)
    for (fold,lead,method),groups in grouped.items():
        overall=groups['all']
        sites=[r for k,r in groups.items() if k.startswith('FR')]
        n=int(overall['cases'])
        if n!=sum(counts[fold,lead,r['group']] for r in sites):
            raise ValueError('Results support does not match the immutable joint mask')
        for metric,power in [('MAE_ug_m3',1),('RMSE_ug_m3',2),('bias_ug_m3',1)]:
            aggregate=sum(int(r['cases'])*float(r[metric])**power for r in sites)/n
            if not isclose(aggregate,float(overall[metric])**power,abs_tol=1e-8):
                raise ValueError('Independent grouped metric reconciliation failed')
        skill_check[fold,lead][method]=sum(float(r['RMSE_ug_m3'])**2 for r in sites)/len(sites)
    for row in intervals:
        mse=skill_check[row['fold'],row['lead_hours']]
        value=1-mse['mos']/mse['raw']
        if not isclose(value,float(row['MSE_skill_mos_over_raw']),abs_tol=1e-10):
            raise ValueError('Primary skill does not reproduce from station-specific RMSE')
    return dict(scored=True,metric_rows=len(metrics),uncertainty_rows=len(intervals),
                primary_case_count=sum(counts.values()),independent_aggregate_check=True)


def run():
    previous=previous_artifacts()
    config,seal=sealed_scope(OUT/'V77_FRANCE_RETROSPECTIVE_PROTOCOL.json')
    clock=published_hourly_crosswalk()
    persisted=load(OUT/'V77_ATMOSUD_EEA_HOURLY_CROSSWALK.json')
    if clock!=persisted['stations']:
        raise ValueError('Reconstructed regulatory clock comparison differs')
    quarters=quarter_label_reconciliation()
    if quarters!=load(OUT/'V77_ATMOSUD_QUARTER_LABEL_DIAGNOSTIC.json')['cases']:
        raise ValueError('Quarter-hour clock reconciliation differs')
    feb=load(V76/'V76_READONLY_CAPTURE_VERIFICATION.json')
    now=load(OUT/'V77_READONLY_CAPTURE_VERIFICATION.json')
    keys=('tasks','authorized_protocol_sha256','budget_gets','budget_storage_bytes','sensor',
          'current_claims','current_poll_receipts','current_final_exists','openaq_requests_from_this_check')
    if any(feb[k]!=now[k] for k in keys) or now['openaq_requests_from_this_check']!=0:
        raise ValueError('Frozen capture evidence differs')
    france=[load(OUT/f'V77_FRANCE_BATCH_{i+1}.json') for i,_ in enumerate(config['acquisition_batches'])]
    for r in france:
        if r['status']=='DOWNLOADED':
            if r['protocol_sha256']!=seal:
                raise ValueError('Forecast archive is not tied to the registered French scope')
            checked_asset(private(),r)
    sites=config['stations']['south']+config['stations']['north']
    observations=[load(OUT/f'V77_EEA_{site}.json') for site in sites]
    for r in observations:
        if r['protocol_sha256']!=seal:
            raise ValueError('Observation receipt differs')
        checked_asset(private(),r)
    a=load(OUT/'V77_GLOBAL_SURFACE_ACQUISITION.json')
    checked_asset(private(),a)
    candidate=OUT/'V77_GLOBAL_PROFILE_ACQUISITION.json'
    checkpoint=OUT/'V77_PROFILE_CHECKPOINT.json'
    source=candidate if candidate.exists() else OUT/'V77_GLOBAL_PROFILE_LAST_POLL.json'
    profile=load(checkpoint if checkpoint.exists() else source)
    if profile.get('bytes'):
        checked_asset(private(),profile)
    full=load(OUT/'V77_FRENCH_OBSERVATION_QUALIFICATION.json')
    funds=load(OUT/'V77_ATMOSUD_HOURLY_ACQUISITION.json')
    item_bytes=sum(r.get('bytes',0) for r in france)
    transfer_overhead=0
    interruption=OUT/'V77_DOWNLOAD_RECOVERY.json'
    if interruption.exists():
        log=load(interruption)
        transfer_overhead=log['recovery_downloaded_bytes']-log['retained_asset_bytes']
    phase=Path.home()
    credential_configs_present=all((phase/f).is_file() for f in ('.cdsapirc','.adsapirc'))
    if not credential_configs_present:
        raise ValueError('A previously available local configuration is missing')
    french_benchmark=verify_aggregates()
    result=dict(**previous,retrospective_protocol_sha256=seal,ads_licence=a['licence'],
                station_observation_bytes=full['eea_bytes'],published_hourly_crosswalk_pairs=sum(x['0']['pairs'] for x in clock.values()),
                quarter_label_common_pairs=sum(x['pairs'] for x in quarters.values()),
                quarter_label_end_aligned_matches=sum(x['alternative_interval_end_labels_within_0_1'] for x in quarters.values()),
                france_forecast_bytes=item_bytes,
                france_cycles_requested_across_downloads=sum(r['cycles'] for r in france if r['status']=='DOWNLOADED'),
                france_complete_cycles_returned=french_benchmark.get('unique_cycles_with_all_four_members'),
                france_forecast_transport_overhead_bytes=transfer_overhead,
                direct_hourly_AASQA_bytes=sum(r['bytes'] for r in funds['items']),surface_bytes=a['bytes'],
                surface_provider_wait_seconds=(datetime.fromisoformat(a['asset_received_utc'])-datetime.fromisoformat(a['submitted_utc'])).total_seconds(),
                profile_bytes=profile.get('bytes',0),profile_status=profile['state'],
                profile_submit_utc=profile['submitted_utc'],profile_latest_poll_utc=profile['last_poll_utc'],
                primary_dataset_transfer_bytes=item_bytes+transfer_overhead+full['eea_bytes']+sum(r['bytes'] for r in funds['items'])+a['bytes']+profile.get('bytes',0),
                input_and_outcome_claims='French hourly observation qualification and forecast support; Chennai source feasibility',
                duplicate_surface_submissions=a['duplicate_surface_posts'],configured_CDS_and_ADS_preserved=True,
                repository_tests_passed=int(re.findall(r'(\d+) passed', (OUT/'V77_TESTS.log').read_text('utf-8-sig'))[-1]),
                scheduled_tasks_verified=len(now['tasks']),openaq_requests=0,
                communications_sent=0,protected_targets_read=False,
                france_benchmark=french_benchmark)
    atomically(OUT/'V77_VERIFICATION.json',result)
    print(json.dumps(result))


if __name__=='__main__':
    run()
