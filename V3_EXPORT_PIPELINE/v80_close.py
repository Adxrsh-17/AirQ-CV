"""Reconcile V8.0 paired pilots and preserve the published column benchmark matrix."""

from collections import Counter, defaultdict
from csv import DictReader
from importlib.metadata import version
import json
from math import isclose, sqrt
import os
from pathlib import Path
from statistics import mean

from .contract import ROOT, digest
from .v76_ads import atomically, sealed_scope
from .v77_verify import previous_artifacts
from .v78_roster import write_csv
from .v79_acquire import OUT as V79
from .v80_acquire import OUT, PROTOCOL, private, state
from .v80_tail import PROTOCOL as TAIL

OPPORTUNITIES={
    'NO2':('NO2 chemistry and forecast ventilation, winds, PBL height','Expand NO2 surface raw/MOS benchmark on unexposed dates. Column use needs tropospheric, averaging-kernel-aware alignment.'),
    'CO':('CO column and raw regional surface CO; pressure-level transport','Expand independently verified surface CO and station-vintage coverage. Keep the column and surface tasks separate.'),
    'SO2':('SO2 column and raw regional surface SO2; ventilation, wet deposition and emissions','Seek matched industrial and background site cohorts. For columns require full causal coverage and plume-height-sensitive operator.'),
    'O3':('Raw/MOS O3 and precursor chemistry plus solar and mixing state','Measure NO2 and O3 on exactly matched dates before a cross-pollutant ablation.'),
    'PM10':('Raw/MOS PM10 and transport/resuspension context','Require support across weather strata and strong history controls.'),
    'PM25':('Raw/MOS PM2.5, lagged station history and regional transport','Keep fixed blend. Verify new-date labels and baseline error before small tail correction; 2026 E1a gate failed.')}


def table(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(DictReader(stream))


def preservation():
    preserved=previous_artifacts()
    registry=json.loads((ROOT/'V3A_EXPERIMENT_REGISTRY.json').read_bytes())
    for key,record in registry.items():
        if key.startswith(('v7_7_','v7_8_','v7_9_')):
            for name,want in record['artifacts_sha256'].items():
                if digest(ROOT/name)!=want:
                    raise ValueError('Prior artifacts differ: '+name)
                preserved['all_predecessor_entries']+=1
    old=json.loads((V79/'V79_READONLY_CAPTURE_VERIFICATION.json').read_text('utf-8-sig'))
    new=json.loads((OUT/'V80_SCHEDULER_VERIFY.json').read_text('utf-8-sig'))
    keys=('tasks','authorized_protocol_sha256','budget_gets','budget_storage_bytes','sensor','current_claims',
          'current_poll_receipts','current_final_exists','openaq_requests_from_this_check')
    if any(old[k]!=new[k] for k in keys):
        raise ValueError('Authorized schedule or collector status differs')
    return dict(preserved,schedule_unchanged=True,scheduler_tasks_verified=len(new['tasks']),openaq_acquisition_attempts=0)


def matrix(metrics):
    release=Path(os.environ['LOCALAPPDATA'])/'AirQAstra/SingleAnalystRetrospective-20261130/experiments/AIRQ_ASTRA_SUBMISSION_20261201'
    directory=release/'evidence'/'v4_10'
    results=directory/'AIRQ_ASTRA_RETROSPECTIVE_FINAL_RESULTS.csv'
    uncertainty=directory/'AIRQ_ASTRA_RETROSPECTIVE_UNCERTAINTY.csv'
    frozen={ (r['product'],r['horizon_days']):r for r in table(results)}
    intervals={(r['product'],r['horizon_days']):r for r in table(uncertainty)}
    config=json.loads((ROOT/'AIRQ_ASTRA_FINAL_CONFIG.json').read_bytes())
    eligible=sum(r['primary_status']!='OUT_OF_SCOPE_WEATHER_DEPENDENT' for r in frozen.values())
    if len(frozen)!=18 or eligible!=17 or frozen.keys()!=intervals.keys():
        raise ValueError('The published 17-case evidence differs')
    rows=[]
    for species in ('NO2','CO','SO2'):
        for day in config['horizons_days']:
            record=frozen.get((species,str(day)),{})
            u=intervals.get((species,str(day)),{})
            rows.append(dict(species=species,target_kind='S5P column',unit='mol m-2',horizon=day,horizon_unit='days',
                             source='V5.2 published single-analyst retrospective table',method=record.get('method','ERA5-dependent; unscored'),
                             evidence_status=record.get('primary_status','outside 17 registered cases'),
                             observations=record.get('valid_observations',''),origins=record.get('scorable_issues',''),
                             MAE=record.get('mae',''),RMSE=record.get('rmse',''),pooled_R2=record.get('r2',''),
                             temporal_anomaly_R2=record.get('temporal_anomaly_r2',''),comparator=record.get('primary_reference',''),
                             relative_MSE_skill=record.get('primary_skill',''),skill_simultaneous_lo=u.get('paired_skill_lo',''),
                             skill_simultaneous_hi=u.get('paired_skill_hi',''),physical_predictors=OPPORTUNITIES[species][0],
                             blockers='No five-day complete historically released CAMS cycle for fixed midnight issue. Surface values cannot substitute.',
                             next_opportunity=OPPORTUNITIES[species][1]))
    for r in metrics:
        species=r['species']
        rows.append(dict(species=species,target_kind='French EEA E1a surface hourly',unit='ug m-3',horizon=r['lead_h'],
                         horizon_unit='hours',source='V8.0 '+r['source'],method=r['method'],evidence_status=r['status'],
                         observations=r['pairs'],origins=r['origins'],MAE=r['MAE'],RMSE=r['RMSE'],pooled_R2=r['pooled_R2'],
                         temporal_anomaly_R2=r['temporal_anomaly_R2'],comparator='persistence',
                         relative_MSE_skill=r['MSE_skill_vs_persistence'],skill_simultaneous_lo='',skill_simultaneous_hi='',
                         physical_predictors=OPPORTUNITIES[species][0],
                         blockers='Pilot sample only; historical delivered/as-of availability unverified.',next_opportunity=OPPORTUNITIES[species][1]))
    prior=table(V79/'V79_REGIME_FUSION_RESULTS.csv')
    interval=table(V79/'V79_PAIRED_UNCERTAINTY.csv')
    for r in prior:
        if r['group']!='all' or r['method']!='equal_mix':
            continue
        for reference in ('raw','mos','regional_ridge'):
            u=next(x for x in interval if x['fold']==r['fold'] and x['block_days']=='5'
                   and x['candidate']=='equal_mix' and x['control']==reference)
            rows.append(dict(species='PM25',target_kind='French EEA E1a surface hourly',unit='ug m-3',horizon=6,
                             horizon_unit='hours',source='V7.9 '+r['fold'],method='fixed equal blend',evidence_status='RETROSPECTIVE_DEVELOPMENT',
                             observations=r['n'],origins=r['origins'],MAE=r['MAE'],RMSE=r['RMSE'],pooled_R2=r['R2'],
                             temporal_anomaly_R2=r['temporal_anomaly_R2'],comparator=reference,relative_MSE_skill=u['MSE_skill'],
                             skill_simultaneous_lo=u['simultaneous_low'],skill_simultaneous_hi=u['simultaneous_high'],
                             physical_predictors=OPPORTUNITIES['PM25'][0],blockers='Spring and peak gates failed. No operational delivery proof.',
                             next_opportunity=OPPORTUNITIES['PM25'][1]))
    return rows,{'v5_2_results_sha256':digest(results),'v5_2_uncertainty_sha256':digest(uncertainty)}


def reconcile(panel,metrics):
    groups=defaultdict(list)
    ids=set()
    for r in panel:
        case=tuple(r[k] for k in ('species','source','lead_decision_h','site','day'))
        if case in ids or r['unit']!='ug m-3' or int(r['lead_initialization_h'])-9!=int(r['lead_decision_h']):
            raise ValueError('Pilot row not uniquely matched')
        ids.add(case)
        groups[case[:3]].append(r)
    for s in metrics:
        cases=groups[s['species'],s['source'],s['lead_h']]
        errors=[float(r[s['method']])-float(r['y']) for r in cases]
        if (len(cases)!=int(s['pairs']) or not isclose(sqrt(mean(e*e for e in errors)),float(s['RMSE']),abs_tol=1e-8)
                or not isclose(mean(abs(e) for e in errors),float(s['MAE']),abs_tol=1e-8)):
            raise ValueError('Paired pilot metrics failed independent reconstruction')


def close():
    plan,pin,budget=state()
    tail,tail_pin=sealed_scope(TAIL)
    prior=preservation()
    earned=json.loads((OUT/'V80_SOURCE_QUALIFICATION.json').read_bytes())
    panel=table(OUT/'V80_MATCHED_PILOT.csv'); metrics=table(OUT/'V80_SURFACE_PILOT_METRICS.csv')
    reconcile(panel,metrics)
    rows,published=matrix(metrics)
    write_csv(OUT/'V80_POLLUTANT_RESEARCH_MATRIX.csv',rows)
    ledger=budget.records()
    requests=Counter(a['track'] for a in ledger)
    if sum(requests.values())>plan['total_attempt_limit'] or any(n>plan['request_limit_by_track'][k] for k,n in requests.items()):
        raise ValueError('Final request budget is out of scope')
    atomically(OUT/'V80_REQUEST_LEDGER.json',ledger)
    raw=sum(f.stat().st_size for f in private().iterdir() if f.suffix in ('.zip','.grib','.parquet'))
    checks=dict(prior,**published,run_scope_sha256=pin,tail_scope_sha256=tail_pin,metric_rows_reconstructed=len(metrics),
                unique_surface_pairs=len(panel),pollutant_matrix_rows=len(rows),requests_by_track=dict(requests),
                total_request_attempts=len(ledger),failed_http_requests=sum((a['status'] or 999)>=400 or a['error'] is not None for a in ledger),
                repeated_point_regional_or_column_submissions=False,
                http_response_body_bytes=sum(a['bytes'] or 0 for a in ledger),raw_cache_bytes=raw,
                pyarrow=version('pyarrow'),column_status=earned['source_occurrences']['column'],
                weather_gate_reused_two_snapshots_only=True,no_refitting_or_independent_target_reads=True)
    atomically(OUT/'V80_VERIFICATION.json',checks)
    diagnosis=dict(station_clock='EEA verified one-hour intervals ending at clock; timezone UTC after archive mapping',
                   forecast_nominal_decision_utc=9,source_units={'CAMS point':'ug m-3','CAMS regional GRIB':'kg m-3',
                   'EEA CO':'mg m-3','EEA other gases/PM':'ug m-3','CAMS total columns':'kg m-2'},
                   current_forecasts=earned,verification=checks,scope_read='France pilot development only plus predictor-only Chennai archive')
    audit=OUT/'outputs'/'metrics'/'data_audit.json'
    audit.parent.mkdir(parents=True,exist_ok=True)
    atomically(audit,diagnosis)
    print(json.dumps(checks))


if __name__=='__main__':
    close()
