"""Verify V9.2 scientific artifacts with the paired saved predictions."""

from collections import defaultdict
import re
from math import isclose,sqrt
from statistics import mean
from zipfile import ZipFile

from .contract import ROOT,digest
from .v76_ads import atomically,sealed_scope
from .v78_roster import write_csv
from .v84_verify import REGISTRY,table
from .v90_ads import load
from .v90_forecast import V81,cache80,cache81
from .v91_kernel import OUT as V91
from .v91_verify import PHASE as P91,verify_lineage
from .v92_forecast import OUT,RULES,boundary

PHASE='v9_2_latency_horizon_tail_and_availability'


def chemistry_inventory():
    import os
    from pathlib import Path
    plan,_ = sealed_scope(RULES)
    archive83 = Path(os.environ['LOCALAPPDATA'])/'AirQAstra/V8-3-Private'
    inspected = {}
    for root in (cache80(),cache81(),archive83):
        for archive in sorted(root.glob('*.zip')):
            with ZipFile(archive) as z:
                dates = sorted({m[1] for n in z.namelist() if (m:=re.search(r'(?:NO2)_hourly_(\d{4}-\d\d-\d\d)_FR\.csv$',n))})
            if dates:
                overlap = sorted({day for day in dates for setup in plan['cohorts'].values()
                                  for a,b in setup['folds'].values() if a<=day<b})
                inspected[root.name+'/'+archive.name] = dict(origins=len(dates),earliest=dates[0],latest=dates[-1],overlap=overlap)
    if not inspected or any(v['overlap'] for v in inspected.values()):
        raise ValueError('Archived chemistry availability contradicts the planned evaluation scope')
    atomically(OUT/'V92_CHEMISTRY_CACHE_AUDIT.json',dict(inspected=inspected,available_matched_dates=0,
                source_requests=0,fresh_raw_or_MOS_scores=0))
    inherited = [r for r in table(V81/'V81_METRICS.csv') if
                 r['species']=='NO2' and r['panel']=='primary' and r['group']=='all' and r['method'] in ('raw','mos')]
    write_csv(OUT/'V92_HISTORICAL_CHEMISTRY_CONTEXT.csv',[
        dict(r,evidence_scope='Historical V8.1 France 2025 exposed panel. Different forecast dates from V9.2.') for r in inherited])
    return len(inspected)


def independent_data():
    plan,_ = sealed_scope(RULES)
    predictions = table(OUT/'V92_PREDICTIONS.csv')
    groups = defaultdict(list)
    heldout = {(cohort,h,fold):{d.date().isoformat() for d in boundary(*limits,h)}
               for cohort,x in plan['cohorts'].items() for h in x['horizons'] for fold,limits in x['folds'].items()}
    unique=set()
    for r in predictions:
        key = r['cohort'],int(r['lead']),r['fold']
        ident = (*key,r['site'],r['day'])
        if (ident in unique or r['day'] not in heldout[key]
                or r['site'] not in plan['cohorts'][r['cohort']]['sites']):
            raise ValueError('Forecast mask or date lineage differs')
        unique.add(ident)
        groups[key].append(r)
    errors = {}
    for m in table(OUT/'V92_METRICS.csv'):
        key = m['cohort'],int(m['lead']),m['fold']
        rows = groups[key]
        z = m['method']
        y = [float(r['y']) for r in rows]
        e = [float(r[z])-float(r['y']) for r in rows]
        ymean = mean(y)
        var = mean((x-ymean)**2 for x in y)
        mse = mean(x*x for x in e)
        sites = {s:[i for i,r in enumerate(rows) if r['site']==s] for s in {r['site'] for r in rows}}
        def within(values):
            return sum(sum((values[i]-center)**2 for i in ix)
                       for ix in sites.values() for center in (mean(values[i] for i in ix),))
        truth,anomaly = within(y),within(e)
        ref = mean((float(r['regional_180'])-float(r['y']))**2 for r in rows)
        assertions = {'mae_ug_m3':mean(abs(x) for x in e),'rmse_ug_m3':sqrt(mse),
                      'pooled_r2':1-mse/var,'temporal_anomaly_r2':1-anomaly/truth,'mse_skill_vs_regional_ridge':1-mse/ref}
        if any(not isclose(val,float(m[k]),abs_tol=1e-11) for k,val in assertions.items()):
            raise ValueError('Latency forecast metric differs')
        if (len(rows),len({r['day'] for r in rows}),len(sites))!=tuple(int(m[k]) for k in ('rows','dates','sites')):
            raise ValueError('Latency support differs')
        errors[*key,z] = mse
    latency = table(OUT/'V92_LATENCY_UNCERTAINTY.csv')
    for u in latency:
        key = u['cohort'],int(u['lead']),u['fold']
        val = 1-errors[*key,u['candidate']]/errors[*key,u['baseline']]
        if not isclose(val,float(u['skill']),abs_tol=1e-10):
            raise ValueError('Latency paired estimate differs')
    tails = table(OUT/'V92_TAIL_PREDICTIONS.csv')
    subsets = defaultdict(list)
    for t in tails:
        subsets[t['cohort'],t['fold']].append(t)
    checks = table(OUT/'V92_TAIL_METRICS.csv')
    for m in checks:
        selected = [r for r in subsets[m['cohort'],m['fold']] if m['group'] in ('all',r['site'])]
        z = m['method']
        high = [r for r in selected if r['high']=='True']
        risks = [r for r in selected if r['risk']=='True']
        false = sum(r['onset']=='False' and r[z+'_alert']=='True' for r in risks)
        covered = [float(r[z+'_lo'])<=float(r['y'])<=float(r[z+'_hi']) for r in selected]
        if (len(high)!=int(m['high_count']) or false!=int(m['false_alarms'])
                or not isclose(mean(covered),float(m['interval_coverage']),abs_tol=1e-11)):
            raise ValueError('Tail support or warning/interval counts differ')
        if high and not isclose(mean(abs(float(r[z])-float(r['y'])) for r in high),float(m['high_mae']),abs_tol=1e-11):
            raise ValueError('Tail absolute error differs')
    intervals = table(OUT/'V92_TAIL_UNCERTAINTY.csv')
    for u in intervals:
        used = [r for r in subsets[u['cohort'],u['fold']] if u['loss']=='MSE' or r['high']=='True']
        loss = (lambda v:v*v) if u['loss']=='MSE' else abs
        a,b = [sum(loss(float(r[m])-float(r['y'])) for r in used) for m in (u['candidate'],u['baseline'])]
        if b and not isclose(1-a/b,float(u['skill']),abs_tol=1e-11):
            raise ValueError('Tail paired estimate differs')
    return dict(point_rows_verified=len(errors),latency_pairs_verified=len(latency),tail_summary_rows_verified=len(checks),
                tail_pair_rows_verified=len(intervals),distinct_forecast_cases=len(predictions))


def check():
    older = verify_lineage()
    idx = load(REGISTRY)
    prev = idx[P91]
    if digest(V91/'V91_ARTIFACT_MANIFEST.json')!=prev['manifest_sha256']:
        raise ValueError('V9.1 manifest changed')
    for path,sha in prev['artifacts_sha256'].items():
        if digest(ROOT/path)!=sha:
            raise ValueError('V9.1 predecessor differed '+path)
    collector = load(OUT/'V92_COLLECTOR.json')
    availability = load(OUT/'V92_CHENNAI_AVAILABILITY.json')
    forecast = load(OUT/'V92_EXECUTION.json')
    _,pin = sealed_scope(RULES)
    if (collector['extra_gets'] or collector['hash_mismatches'] or collector['scheduler_changes']
            or availability['acquisition_attempts'] or forecast['scope_sha256']!=pin
            or forecast['protected_target_access'] or forecast['research_acquisition_requests']):
        raise ValueError('Project boundary or collector state differs')
    return dict(predecessor_entries=older['previous_entries_verified']+len(prev['artifacts_sha256']),
                frozen_v5_2_entries=older['frozen_v5_2_seals'],protected_protocol_sha256=older['protected_protocol_sha256'],
                independent_recalculation=independent_data(),protected_target_accesses=0,
                data_acquisition_requests=0,openaq_added_requests=0,
                unexecuted_native_proposal_sha256=availability['proposal_sha256'])


def seal():
    proof = check()
    atomically(OUT/'V92_VERIFICATION.json',proof)
    paths = [p for p in OUT.rglob('*') if p.is_file() and p.name!='V92_ARTIFACT_MANIFEST.json']
    paths.extend((ROOT/'V3_EXPORT_PIPELINE').glob('v92_*.py'))
    paths.extend((ROOT/'V3_EXPORT_PIPELINE/tests').glob('test_v92_*.py'))
    paths.append(ROOT/'docs/adr/051_v92_latency_horizon_and_high_errors.md')
    pins = {p.relative_to(ROOT).as_posix():digest(p) for p in sorted(paths)}
    atomically(OUT/'V92_ARTIFACT_MANIFEST.json',pins)
    registry = load(REGISTRY)
    entry = dict(status='ONE_HOUR_60_MINUTE_SIMULATED_GATE_PASSED_TAIL_AND_COLUMN_CLOSED',
                 directory=OUT.relative_to(ROOT).as_posix(),artifacts_sha256=pins,
                 manifest_sha256=digest(OUT/'V92_ARTIFACT_MANIFEST.json'),protected_target_accesses=0)
    if PHASE in registry and registry[PHASE]!=entry:
        raise ValueError('V9.2 release seal differs')
    if PHASE not in registry:
        registry[PHASE]=entry
        atomically(REGISTRY,registry)
    return len(pins)


if __name__=='__main__':
    import sys
    print(seal() if '--seal' in sys.argv else chemistry_inventory() if '--chemistry' in sys.argv else check())
