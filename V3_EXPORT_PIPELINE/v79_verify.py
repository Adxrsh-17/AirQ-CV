"""Verify V7.9 with saved predictions, without fitting or resampling again."""

from collections import defaultdict
import csv
import gzip
import json
from math import isclose
from statistics import mean

from .contract import digest
from .v76_ads import atomically, sealed_scope
from .v79_acquire import OUT
from .v79_benchmark import CONTENTION, FOLDS, PROTOCOL
from .v79_fusion import CANDIDATES, METHODS
from .v79_preflight import date_groups


def read_table(name):
    with (OUT/name).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def equal_mse(rows,method):
    bysite=defaultdict(list)
    for row in rows:
        bysite[row['site']].append((float(row[method])-float(row['y']))**2)
    return mean(mean(e) for e in bysite.values())


def verify_rows(rows,scores):
    for score in scores:
        group=score.get('group','all')
        selected=[r for r in rows if group in ('all',r['site'],r['zone'],r['era5_diagnostic'])]
        method=score['method']
        errors=[float(r[method])-float(r['y']) for r in selected]
        covered=[float(r[method+'_lo'])<=float(r['y'])<=float(r[method+'_hi']) for r in selected]
        peak=[float(r['y'])>=float(r['pm_threshold']) for r in selected]
        brier=mean((float(r[method+'_prob'])-p)**2 for r,p in zip(selected,peak,strict=True))
        if len(selected)!=int(score['n']) or sum(peak)!=int(score['events']):
            raise ValueError('Inconsistent matching or event support')
        expected=dict(MAE=mean(map(abs,errors)),RMSE=mean(e**2 for e in errors)**.5,
                      bias=mean(errors),Brier=brier,interval_90_coverage=mean(covered))
        if any(not isclose(float(score[k]),v,abs_tol=1e-10) for k,v in expected.items()):
            raise ValueError(f'Metric reconstruction failed for {method}, {group}')


def assess(plan,proof,metrics,geo,intervals,windows):
    primary={(r['fold'],r['group'],r['method']):r for r in metrics}
    reports={}
    for candidate in CANDIDATES:
        selected=[r for r in intervals if r['candidate']==candidate]
        main=[r for r in selected if r['block_days']=='5']
        age_window=[r for r in windows if r['method']==candidate]
        high_checks=[]
        for fold in FOLDS:
            a=primary[fold,'all',candidate]
            for comparator in ('raw','mos'):
                b=primary[fold,'all',comparator]
                failures=[key for key,passed in dict(
                    peak_MAE=float(a['peak_MAE'])<=float(b['peak_MAE'])+.5,
                    absolute_peak_bias=abs(float(a['peak_bias']))<=abs(float(b['peak_bias']))+.5,
                    Brier=float(a['Brier'])<=float(b['Brier']),peak_coverage=float(a['peak_coverage'])>=.85,
                    width=float(a['interval_width'])<=1.25*float(b['interval_width'])).items() if not passed]
                if failures:
                    high_checks.append(dict(fold=fold,control=comparator,failed=failures))
        guard=[r for r in geo if r['method']==candidate]
        guard.extend(primary[fold,label,candidate] for fold in FOLDS for label in ('wet','dry'))
        gates=dict(support=all(proof['counts'][f][f'{group}_origins']>=plan['min_support'][f'{group}_origins_each_fold']
                               for f in FOLDS for group in ('high','wet','dry')),
                   main=all(float(r['MSE_skill'])>=.05 and float(r['simultaneous_low'])>0 for r in main),
                   block_sensitivity=all(float(r['simultaneous_low'])>0 for r in selected if r['block_days']!='5'),
                   window_sensitivity=all(float(r[k])>0 for r in age_window for k in ('skill_raw','skill_mos')),
                   geography_and_weather=all(min(float(r['skill_raw']),float(r['skill_mos']))>=-.05
                                              for r in guard if int(r['origins'])>=20),
                   high_pollution=not high_checks)
        reports[candidate]=dict(gates=gates,promoted=all(gates.values()),high_pollution_failures=high_checks,
            primary_failures=[dict(fold=r['fold'],control=r['control']) for r in main
                              if float(r['MSE_skill'])<.05 or float(r['simultaneous_low'])<=0])
    return reports


def run():
    plan,pin=sealed_scope(PROTOCOL)
    proof=json.loads((OUT/'V79_EXECUTION.json').read_bytes())
    if proof['protocol_sha256']!=pin:
        raise ValueError('Results belong to a different protocol')
    scope=json.loads((OUT/'V79_ACQUISITION_SCOPE.json').read_bytes())
    scheduled=date_groups(scope)
    with gzip.open(OUT/'V79_MATCHED_PREDICTIONS.csv.gz','rt',encoding='utf-8',newline='') as stream:
        rows=list(csv.DictReader(stream))
    keys=[(r['fit_zone'],r['fold'],r['issue'],r['site']) for r in rows]
    if len(set(keys))!=len(keys) or len(keys)!=proof['prediction_rows']:
        raise ValueError('Duplicate or missing saved prediction')
    if any(r['issue'] not in scheduled[r['fold']] or r['site'] not in plan['groups'][r['zone']]
           or r['fit_zone']==r['zone'] or r['age']!='3' for r in rows):
        raise ValueError('Causal time or held-out site mismatch')
    metrics=read_table('V79_REGIME_FUSION_RESULTS.csv')
    geo=read_table('V79_GEOGRAPHIC_GENERALIZATION.csv')
    intervals=read_table('V79_PAIRED_UNCERTAINTY.csv')
    windows=read_table('V79_WINDOW_SENSITIVITY.csv')
    if len({(r['fold'],r['group'],r['method']) for r in metrics})!=proof['metrics_rows']:
        raise ValueError('Primary metrics are incomplete')
    expected={(f,c,r,str(b)) for f in FOLDS for c in CANDIDATES for r in CONTENTION for b in plan['bootstrap']['block_days']}
    actual={(r['fold'],r['candidate'],r['control'],r['block_days']) for r in intervals}
    if actual!=expected or len(intervals)!=len(expected):
        raise ValueError('Paired bootstrap family differs')
    for fold in FOLDS:
        primary=[r for r in rows if r['fold']==fold and r['fit_zone']=='all']
        if len(primary)!=proof['counts'][fold]['pairs'] or len({r['issue'] for r in primary})!=proof['counts'][fold]['origins']:
            raise ValueError('Primary panel support differs')
        verify_rows(primary,[r for r in metrics if r['fold']==fold])
        for zone in ('north','south'):
            verify_rows([r for r in rows if r['fold']==fold and r['fit_zone']==zone],
                        [r for r in geo if r['fold']==fold and r['fit_zone']==zone])
        mse={m:equal_mse(primary,m) for m in METHODS}
        for comparison in intervals:
            if comparison['fold']!=fold:
                continue
            skill=1-mse[comparison['candidate']]/mse[comparison['control']]
            endpoint=float(comparison['MSE_skill'])
            if (not isclose(skill,endpoint,abs_tol=1e-10) or int(comparison['draws'])!=plan['bootstrap']['draws']
                or not float(comparison['simultaneous_low'])<=endpoint<=float(comparison['simultaneous_high'])):
                raise ValueError('Paired skill estimate or simultaneous bound differs')
    decision=assess(plan,proof,metrics,geo,intervals,windows)
    atomically(OUT/'V79_PROMOTION_GATES.json',decision)
    hashes={f.name:digest(f) for f in OUT.glob('V79_*.csv*')}
    result=dict(metrics_reproduced=len(metrics)+len(geo),weighted_skill_estimates_reproduced=len(intervals),
                interval_structure_verified=len(intervals),resampling_repeated=False,model_refit=False,
                prediction_sha256=digest(OUT/'V79_MATCHED_PREDICTIONS.csv.gz'),sealed_protocol_sha256=pin,
                promoted=[m for m,r in decision.items() if r['promoted']],data_sha256=hashes)
    atomically(OUT/'V79_VERIFICATION.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='data_sha256'}))


if __name__=='__main__':
    run()
