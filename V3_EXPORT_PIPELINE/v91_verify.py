"""Recompute metrics and verify V9.1 evidence without fitting or acquisition."""

from datetime import date, timedelta
from math import isclose, sqrt
from statistics import mean

from .contract import ROOT, digest
from .v76_ads import atomically, sealed_scope
from .v84_verify import REGISTRY, table
from .v90_ads import OUT as V90, load
from .v90_forecast import PROTOCOL
from .v90_verify import PHASE as PREVIOUS_PHASE, run as previous_checks
from .v91_information import FRESH, REFERENCE
from .v91_kernel import OUT, PLAN91

PHASE = 'v9_1_predictive_information_and_kernel_cost'


def verify_metrics(prefix):
    design,_ = sealed_scope(PROTOCOL)
    plan,_ = sealed_scope(FRESH)
    predictions = table(OUT/f'{prefix}_PREDICTIONS.csv')
    metrics = table(OUT/f'{prefix}_METRICS.csv')
    uncertainty = table(OUT/f'{prefix}_UNCERTAINTY.csv')
    unique = {(r['day'],r['site']) for r in predictions}
    if len(unique)!=len(predictions):
        raise ValueError('Matched predictions repeat station and date')
    if prefix=='V91_FRESH':
        for r in predictions:
            a,b = plan['folds'][r['fold']]
            first = date.fromisoformat(a)+timedelta(days=plan['embargo_days'])
            if not first.isoformat()<=r['day']<b or any(name.startswith('oracle') for name in r):
                raise ValueError('Fresh forecast archive contains forbidden chronology or future features')
    for item in metrics:
        panel = [r for r in predictions if r['fold']==item['fold']
                 and item['group'] in ('all',r['site'],design['stations'][r['site']][0])]
        observations = [float(r['y']) for r in panel]
        errors = [float(r[item['method']])-b for r,b in zip(panel,observations,strict=True)]
        pooled = mean(observations)
        expected_rmse = sqrt(mean(x*x for x in errors))
        ref = mean((float(r[REFERENCE])-float(r['y']))**2 for r in panel)
        by_site = {s:([(r,y,e) for r,y,e in zip(panel,observations,errors,strict=True) if r['site']==s])
                   for s in {r['site'] for r in panel}}
        site_mean_y = {s:mean(y for _,y,_ in v) for s,v in by_site.items()}
        site_mean_e = {s:mean(e for _,_,e in v) for s,v in by_site.items()}
        within_y = sum((y-site_mean_y[s])**2 for s,v in by_site.items() for _,y,_ in v)
        within_e = sum((e-site_mean_e[s])**2 for s,v in by_site.items() for _,_,e in v)
        expected = {'rows':len(panel),'dates':len({r['day'] for r in panel}),'mae_ug_m3':mean(abs(x) for x in errors),
                    'rmse_ug_m3':expected_rmse,'pooled_r2':1-expected_rmse**2/mean((y-pooled)**2 for y in observations),
                    'temporal_anomaly_r2':1-within_e/within_y,'mse_skill_vs_regional_ridge':1-expected_rmse**2/ref}
        if any(not isclose(float(item[k]),value,abs_tol=1e-11) for k,value in expected.items()):
            raise ValueError('Independent metric calculation differs')
    for item in uncertainty:
        joined = [r for r in predictions if r['fold']==item['fold']]
        a,b = [sum((float(r[m])-float(r['y']))**2 for r in joined) for m in (item['candidate'],item['control'])]
        if not isclose(1-a/b,float(item['mse_skill']),abs_tol=1e-11):
            raise ValueError('Bootstrap point estimate differs')
    return dict(predictions=len(predictions),metrics_checked=len(metrics),paired_point_checks=len(uncertainty))


def verify_attribution():
    original = table(V90/'V90_FRANCE_NO2_MATCHED_PREDICTIONS.csv')
    proof = table(OUT/'V91_NO2_ATTRIBUTION.csv')
    tables = load(OUT/'V91_NO2_TAIL_SUMMARY.json')['folds']
    for fold in tables:
        label = fold['fold']
        rows = [r for r in original if r['fold']==label]
        d = [(float(r['phase_anomaly_ridge'])-float(r['y']))**2-(float(r[REFERENCE])-float(r['y']))**2 for r in rows]
        mse = mean(d)
        if not isclose(mse,fold['mse_delta'],abs_tol=1e-11):
            raise ValueError('V9.0 mean error attribution differs')
        strata = {r['stratum'] for r in proof if r['fold']==label}
        for kind in strata:
            matches = [r for r in proof if r['fold']==label and r['stratum']==kind]
            if (sum(int(r['rows']) for r in matches)!=len(rows)
                    or not isclose(sum(float(r['contribution_to_pooled_delta_mse']) for r in matches),mse,abs_tol=1e-11)):
                raise ValueError('Exhaustive error partitions failed to close')
    return len(proof)


def verify_lineage():
    base = previous_checks()
    registry = load(REGISTRY)
    predecessor = registry[PREVIOUS_PHASE]
    if digest(V90/'V90_ARTIFACT_MANIFEST.json')!=predecessor['manifest_sha256']:
        raise ValueError('V9.0 manifest changed')
    for rel,wanted in predecessor['artifacts_sha256'].items():
        if digest(ROOT/rel)!=wanted:
            raise ValueError('V9.0 predecessor file differs '+rel)
    result = load(OUT/'V91_NATIVE_KERNEL_EXACT_COST.json')
    proposed,_ = sealed_scope(OUT/'V91_NATIVE_KERNEL_SUPPLEMENT_PROPOSAL.json')
    _, scope_pin = sealed_scope(PLAN91)
    if result['scope_sha256']!=scope_pin or result['source_requests'] or result['satellite_outcomes_read']:
        raise ValueError('Native audit outside sealed scope')
    transfer = 0
    for orbit in proposed['range_plan']:
        total = 0
        for pair in orbit['ranges']:
            lo,hi = map(int,pair.split('=',1)[-1].split('-'))
            total += hi-lo+1
        measured = result['orbits'][orbit['orbit']]
        if (total,orbit['ranges'],orbit['pixels'])!=(measured['exact_missing_bytes'],measured['exact_ranges'],measured['pixels']) or measured['fits_current_cap']:
            raise ValueError('Native cost certificate and proposed budget differ')
        transfer += total
    if transfer!=proposed['exact_additional_body_bytes']:
        raise ValueError('Native combined budget differs')
    fresh = verify_metrics('V91_FRESH')
    diagnostic = verify_metrics('V91_DIAGNOSTIC')
    collector = load(OUT/'V91_COLLECTOR.json')
    if any(collector.get(k) for k in ('added_gets','file_digest_mismatches','scheduler_changes','restricted_values_exported')):
        raise ValueError('Collector limits or integrity violated')
    return dict(previous_entries_verified=base['predecessor_entries']+len(predecessor['artifacts_sha256']),
                frozen_v5_2_seals=base['protected_v5_2_entries'],protected_protocol_sha256=base['protected_protocol_sha256'],
                fresh=fresh,diagnostic=diagnostic,verified_attribution_rows=verify_attribution(),native_supplement_bytes=transfer,
                protected_target_reads=0,research_acquisition_requests=0,added_openaq=0)


def seal():
    report = verify_lineage()
    atomically(OUT/'V91_VERIFICATION.json',report)
    files = [p for p in OUT.rglob('*') if p.is_file() and p.name!='V91_ARTIFACT_MANIFEST.json']
    files.extend((ROOT/'V3_EXPORT_PIPELINE').glob('v91_*.py'))
    files.extend((ROOT/'V3_EXPORT_PIPELINE/tests').glob('test_v91_*.py'))
    files.append(ROOT/'docs/adr/050_v91_information_and_native_kernel_ranges.md')
    hashes = {p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files)}
    manifest = OUT/'V91_ARTIFACT_MANIFEST.json'
    atomically(manifest,hashes)
    registry = load(REGISTRY)
    entry = dict(status='FRESH_LATENCY_SCENARIO_BELOW_THRESHOLD_NATIVE_TRANSFER_PROPOSAL_ONLY',
                 directory=OUT.relative_to(ROOT).as_posix(),artifacts_sha256=hashes,manifest_sha256=digest(manifest),
                 supplement_proposal_sha256=digest(OUT/'V91_NATIVE_KERNEL_SUPPLEMENT_PROPOSAL.json'))
    if PHASE in registry and registry[PHASE]!=entry:
        raise ValueError('V9.1 registry seal differs')
    if PHASE not in registry:
        registry[PHASE]=entry
        atomically(REGISTRY,registry)
    return len(hashes)


if __name__=='__main__':
    import sys
    print(seal() if '--seal' in sys.argv else verify_lineage())
