"""Reconcile saved V9.0 evidence without refitting or accessing held-out inputs."""

from datetime import datetime, timedelta, timezone
from math import isclose, sqrt
from statistics import mean, quantiles

from .contract import ROOT, digest
from .v76_ads import atomically, sealed_scope
from .v76_qualification import checked_asset
from .v82_provenance import timing
from .v84_verify import REGISTRY, table
from .v89_verify import PHASE as V89_PHASE, run as verify89
from .v90_ads import OUT, RECEIPT, load, private
from .v90_forecast import PROTOCOL
from .v90_native import PLAN

PHASE = 'v9_0_native_recovery_and_fresh_french_no2'


def freshness_window(inv, calendar, excluded, half):
    targets, earlier, lags = 0, 0, []
    for day in calendar:
        date = datetime.fromisoformat(day).date()
        if day in excluded or ('H1' if date.month<7 else 'H2')!=half:
            continue
        candidates = [r for r in inv if r['date']==day]
        if not candidates:
            continue
        targets += 1
        issue = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)-timedelta(hours=12)
        candidates = [datetime.fromisoformat(r['interval_end']) for r in inv
                      if r['publication'] and issue-timedelta(days=20)<=datetime.fromisoformat(r['interval_end'])<=issue
                      and datetime.fromisoformat(r['publication'])<=issue]
        if candidates:
            earlier += 1
            lags.append((issue-max(candidates)).total_seconds()/86400)
    return dict(geometrically_catalogued_dates=targets,catalog_history_within_20d=earlier,
                lag_days_min=min(lags,default=None),lag_days_max=max(lags,default=None),
                lag_days_median=quantiles(lags,n=2)[0] if len(lags)>1 else (lags[0] if lags else None))


def cohort():
    archive = ROOT/'experiments/AIRQ_ASTRA_V8_7_COVERAGE_20261207'
    inventory = table(archive/'V87_OVERPASS_INVENTORY.csv')
    overpass = [r for r in inventory if r['gas']=='NO2' and r['online']=='True'
                and r['roi_center_contained']=='True' and r['geometry_evidence']=='CDSE_PRODUCT_POLYGON']
    pilot = table(OUT/'V90_NATIVE_OPERATOR_ORIGINS.csv')
    excluded = {r['date'] for r in pilot if r['gas']=='NO2'}
    columns = load(OUT/'V90_MINIMAL_NATIVE_QUALIFICATION.json')
    date_support = {half:freshness_window(overpass,sorted({r['date'] for r in overpass}),excluded,half) for half in ('H1','H2')}
    for half in date_support:
        chosen = {d for d in excluded if ('H1' if d[5:7]<'07' else 'H2')==half}
        date_support[half].update(pilot_dates=len(chosen),
                                  pilot_operator_dates=len(chosen.intersection(columns['qualified_no2_origins'])))
    pressure_only = len({r['date'] for r in pilot if r['gas']=='NO2' and int(r['complete'])>=3}
                        | {r['day'] for r in columns['per_orbit'].values() if r['complete_pressure_candidates']>=3})
    limits = [r['minimum_kernel_bytes'] for r in columns['per_orbit'].values()]
    receipt = load(RECEIPT)
    result = dict(status='SCORING_NOT_ADMITTED',excluded_pilot_dates=sorted(excluded),phase_minimum=72,
                  qualifications=['24 training/calibration date blocks','24 effective held-out date blocks in each forward fold'],
                  seasonal_catalogue=date_support,actual_profile_cycles=6,actual_pressure_surface_cycles=4,
                  native_dates_with_pressure_support=pressure_only,physically_complete_origins=len(columns['qualified_no2_origins']),
                  verified_issue_available_local_histories=0,subject_to_independent_historical_delivery_audit=True,
                  ads_measured_profile_payload_per_sampled_cycle_bytes=receipt['bytes']/6,
                  ads_projected_profile_payload_if_72_cycles_bytes=receipt['bytes']*12,
                  kernel_remaining_bytes_per_sampled_late_date=limits,
                  illustrative_72_late_layout_kernel_bytes=[72*min(limits),72*max(limits)],
                  projection_boundaries='Byte scaling assumes same region and subset layout. Kernel examples do not generalize to unscreened orbits. Excludes surface and history, setup, failed geometries and any extra dates required for effective support. No extrapolated qualification yield.',
                  new_network_requests=0,scoring=0)
    atomically(OUT/'V90_COLUMN_COHORT_FEASIBILITY.json',result)
    return result


def verify_predictions():
    schedule, _ = sealed_scope(PROTOCOL)
    observations = table(OUT/'V90_FRANCE_NO2_MATCHED_PREDICTIONS.csv')
    metrics = table(OUT/'V90_FRANCE_NO2_METRICS.csv')
    old = ROOT/'experiments/AIRQ_ASTRA_V8_1_COMPETITIVE_GASES_20261205'
    exposed = {r['issue'][:10] for r in archived_predictions(old/'V81_MATCHED_PREDICTIONS.csv.gz') if 'issue' in r}
    occupied = set()
    checked = 0
    for r in observations:
        lo, hi = schedule['evaluation'][r['fold']]
        if (r['day'],r['site']) in occupied or not (lo<=r['day']<hi) or r['day'] in exposed:
            raise ValueError('Repeated or previously exposed French evaluation origin')
        occupied.add((r['day'],r['site']))
    for m in metrics:
        panel = [r for r in observations if r['fold']==m['fold'] and
                 m['group'] in (r['site'],schedule['stations'][r['site']][0],'all')]
        method = m['method']
        y = [float(r['y']) for r in panel]
        error = [float(r[method])-b for r,b in zip(panel,y,strict=True)]
        control = [(float(r['regional_ridge'])-b)**2 for r,b in zip(panel,y,strict=True)]
        mse = mean(x*x for x in error)
        by_site = {r['site'] for r in panel}
        local_y = {s:mean(b for r,b in zip(panel,y,strict=True) if r['site']==s) for s in by_site}
        local_e = {s:mean(b for r,b in zip(panel,error,strict=True) if r['site']==s) for s in by_site}
        y_variance = mean((b-local_y[r['site']])**2 for r,b in zip(panel,y,strict=True))
        e_variance = mean((b-local_e[r['site']])**2 for r,b in zip(panel,error,strict=True))
        estimates = dict(rows=len(y),dates=len({r['day'] for r in panel}),sites=len(by_site),
                         mae_ug_m3=mean(abs(e) for e in error),rmse_ug_m3=sqrt(mse),bias_ug_m3=mean(error),
                         pooled_r2=1-mse/mean((b-mean(y))**2 for b in y),
                         temporal_anomaly_r2=1-e_variance/y_variance,mse_skill_vs_regional_ridge=1-mse/mean(control))
        if any(not isclose(value,float(m[key]),abs_tol=1e-11,rel_tol=1e-11) for key,value in estimates.items()):
            raise ValueError('Saved metric fails independent calculation')
        checked += 1
    uncertainty = table(OUT/'V90_FRANCE_NO2_UNCERTAINTY.csv')
    for item in uncertainty:
        matched = [r for r in observations if r['fold']==item['fold']]
        y = [float(r['y']) for r in matched]
        sums = [sum((float(r[k])-b)**2 for r,b in zip(matched,y,strict=True))
                for k in (item['candidate'],item['control'])]
        if not isclose(1-sums[0]/sums[1],float(item['point']),abs_tol=1e-11):
            raise ValueError('Paired error point estimate differs')
    return dict(rows=len(observations),metric_rows_recomputed=checked,uncertainty_point_estimates=len(uncertainty),
                previous_v81_issue_dates_checked=len(exposed))


def archived_predictions(path):
    import csv
    import gzip
    with gzip.open(path,'rt',encoding='utf-8',newline='') as data:
        yield from csv.DictReader(data)


def run():
    predecessor = verify89()
    registry = load(REGISTRY)
    supplements = registry[V89_PHASE]['artifacts_sha256']
    for name, wanted in supplements.items():
        if digest(ROOT/name)!=wanted:
            raise ValueError('Predecessor changed: '+name)
    checked_asset(private(), load(RECEIPT))
    ads = load(OUT/'V90_ADS_RECOVERY_LEDGER.json')
    config,pin = sealed_scope(OUT/'V90_ADS_RECOVERY_SCOPE.json')
    if (len(ads)>config['total_attempt_limit']
            or any(row['method']!='GET' or row['pin']!=pin for row in ads)
            or sum(row['purpose']=='saved job status' for row in ads)>config['max_status_checks']):
        raise ValueError('ADS replay exceeds authorization')
    limits, pin = sealed_scope(PLAN)
    native_requests = []
    for orbit in limits['orbits']:
        for mode in ('SCREEN','ANCILLARY','MINIMAL_KERNEL'):
            path = OUT/f'V90_{orbit}_{mode}_LEDGER.json'
            if path.exists():
                native_requests.extend(load(path))
    by_source = dict(ADS=timing(ads), S5P=timing(native_requests))
    if any(r['method']!='GET' or r['pin']!=pin for r in native_requests):
        raise ValueError('Native recovery source differs')
    retained = []
    for orbit in limits['orbits']:
        root = private()/f'NO2_{orbit}'
        for record in (*root.glob('screen_*.json'),*root.glob('ancillary_*.json')):
            receipt = load(record)
            body = checked_asset(root,receipt)
            retained.append(body.stat().st_size)
    if len(retained)!=len(native_requests) or sum(retained)!=by_source['S5P']['received_bytes']:
        raise ValueError('Native body digests or transfer counts differ')
    collector = load(OUT/'V90_COLLECTOR_FRESHNESS.json')
    if collector['extra_requests'] or collector['scheduler_changes'] or collector['verified_hash_mismatches']:
        raise ValueError('Collector receipt exceeds read-only scope')
    return dict(predecessor_entries=len(supplements)+predecessor['verified_predecessor_entries'],
                protected_v5_2_entries=predecessor['v5_2_seals'],protected_protocol_sha256=predecessor['independent_protocol_sha256'],
                original_review_sha256=registry[V89_PHASE+'_independent_review']['archive_sha256'],
                independent_french_recomputation=verify_predictions(),target_accesses_protected=0,
                additional_openaq_requests=0,source_resources=by_source,verified_native_body_hashes=len(retained),
                satellite_scoring=0)


def seal():
    result = run()
    verification = OUT/'V90_VERIFICATION.json'
    if verification.exists():
        if load(verification)!=result:
            raise ValueError('V9.0 verification differs')
    else:
        atomically(verification,result)
    files = [p for p in OUT.rglob('*') if p.is_file() and p.name!='V90_ARTIFACT_MANIFEST.json']
    files.extend((ROOT/'V3_EXPORT_PIPELINE').glob('v90_*.py'))
    files.extend((ROOT/'V3_EXPORT_PIPELINE/tests').glob('test_v90_*.py'))
    files.append(ROOT/'docs/adr/049_v90_native_range_gate_and_no2_phase.md')
    files.append(ROOT/load(OUT/'V90_REVIEW_PORTABILITY.json')['name'])
    seals = {p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files)}
    atomically(OUT/'V90_ARTIFACT_MANIFEST.json',seals)
    registry = load(REGISTRY)
    entry = dict(status='NATIVE_KERNEL_BUDGET_FAILED_AND_FRESH_FRENCH_NO2_NO_PROMOTION',
                 directory=OUT.relative_to(ROOT).as_posix(),artifacts_sha256=seals,
                 manifest_sha256=digest(OUT/'V90_ARTIFACT_MANIFEST.json'),protected_target_accesses=0)
    if PHASE in registry and entry!=registry[PHASE]:
        raise ValueError('V9.0 registry seal differs')
    if PHASE not in registry:
        registry[PHASE] = entry
        atomically(REGISTRY,registry)
    return len(seals)


if __name__ == '__main__':
    import sys
    print(seal() if '--seal' in sys.argv else cohort() if '--cohort' in sys.argv else run())
