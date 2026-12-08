"""Reconcile saved experiment evidence and verify predecessor preservation without fitting."""

from collections import defaultdict
import json
from math import isclose, sqrt
from statistics import fmean, pvariance
from time import perf_counter

import numpy as np

from .contract import ROOT, digest, utc
from .v6_uk_benchmark import records
from .v6_uk_verify import ancestors
from .v66_verify import verify_or_record
from .v67_short import CACHE, OUT, HOUR, scope


def close(reported, expected):
    if expected is None:
        assert reported==''
    elif not isclose(float(reported),expected,abs_tol=1e-10,rel_tol=1e-10):
        raise ValueError(f'Saved metric did not verify ({reported})')


def load(path):
    rows=records(path)
    return [dict(r,issue=utc(r['issue']),terminal=utc(r['terminal']),cutoff=utc(r['cutoff']),lead=int(r['lead'])) for r in rows]


def selection(saved,report):
    return [r for r in saved if r['lead']==int(report['lead']) and report['fold'] in ('all',r['fold']) and
            ('panel' not in report or r['panel']==report['panel'])]


def point(saved,totals):
    for row in totals:
        source=selection(saved,row); assert len(source)==int(row['n'])
        method=row['method']; y=[float(r['y']) for r in source]; lost=[float(r[method])-a for r,a in zip(source,y,strict=True)]
        mse=fmean(x*x for x in lost); variance=pvariance(y)
        base=pvariance(a-float(r['calendar']) for a,r in zip(y,source,strict=True))
        for metric,val in (('rmse',sqrt(mse)),('mae',fmean(map(abs,lost))),('bias',fmean(lost)),
                           ('r2',1-mse/variance if variance else None),('anomaly_r2',1-mse/base if base else None)):
            close(row[metric],val)
    return len(totals)


def decisions(saved,totals):
    for row in totals:
        source=selection(saved,row); assert len(source)==int(row['n'])
        obs=[int(r['actual']) for r in source]; prob=[float(r[row['method']]) for r in source]
        positives=sum(obs); assert int(row['events'])==positives
        close(row['brier'],fmean((l-p)**2 for l,p in zip(obs,prob,strict=True)))
        bins=defaultdict(list)
        for label,value in zip(obs,prob,strict=True): bins[value].append(label)
        ap=ones=seen=0
        for p in sorted(bins,reverse=True):
            current=sum(bins[p]); ones+=current; seen+=len(bins[p]); ap+=current/positives*ones/seen if positives else 0
        close(row['ap'],ap if positives else None)
        covered=fmean(float(r['low'])<=float(r['y'])<=float(r['high']) for r in source)
        close(row['central80_coverage'],covered)
    return len(totals)


def boot(saved,reports,outcome):
    for report in reports:
        total=np.zeros(2); sample=np.zeros((2000,2)); groups=defaultdict(dict)
        for r in selection(saved,report):
            t=r['issue']; month=groups[t.year,t.month]; block=month.setdefault((t.day-1)//7,[[],[]])
            for i,method in enumerate((report['candidate'],report['reference'])):
                block[i].append((float(r[method])-float(r[outcome]))**2)
        rng=np.random.default_rng(6707); blocks=0
        for _,m in sorted(groups.items()):
            mse=np.array([[sum(v) for v in values] for values in m.values()]); blocks+=len(m)
            total+=mse.sum(0)
            draws=rng.integers(0,len(m),size=(2000,len(m)))
            sample+=mse[draws].sum(1)
        assert int(report['blocks'])==blocks
        if not total[1] or np.any(sample[:,1]==0):
            close(report['skill'],None); continue
        close(report['skill'],1-total[0]/total[1])
        for name,val in zip(('lower95','upper95','lower99','upper99'),np.quantile(1-sample[:,0]/sample[:,1],[.025,.975,.005,.995]),strict=True):
            close(report[name],val)
    return len(reports)


def check_cases(rows):
    keys={(r['issue'],r['site'],r['lead'],r.get('panel')) for r in rows}
    assert len(keys)==len(rows)
    for r in rows:
        assert r['issue'].year==2023 and r['cutoff']==r['issue']-HOUR and r['terminal']==r['issue']+r['lead']*HOUR
    return {(r['issue'],r['site'],r['lead']):r['y'] for r in rows}


def run():
    start=perf_counter(); scope(); scope('PRIVILEGED_DIAGNOSTIC')
    registry=json.loads((ROOT/'V3A_EXPERIMENT_REGISTRY.json').read_bytes()); preservation=ancestors()
    for tag in ('v6_3_surface_development_benchmark','v6_4_surface_benchmark_recovery','v6_5_information_and_audit_recovery','v6_6_forecast_information_and_india_transfer'):
        paths=registry[tag]['artifacts_sha256']
        assert all(digest(ROOT/p)==h for p,h in paths.items()); preservation[tag]=len(paths)
    source_hash=digest(ROOT/'AIRQ_ASTRA_V6_INDEPENDENT_REVIEW.zip')
    assert source_hash=='6a001fb925883245f59c65f5c320c845df7b160acf5833a508bab93b58ac84b7'
    counts=dict(point_rows=0,event_rows=0,paired_intervals=0,delay_intervals_retained=0)
    for region in ('UK','India'):
        base=OUT if region=='UK' else CACHE
        p=load(base/f'{region.upper()}_SHORT_PREDICTIONS.csv'); e=load(base/f'{region.upper()}_SHORT_EVENTS.csv')
        assert check_cases(p)==check_cases(e)
        if region=='UK':
            matched=check_cases(p)
        counts['point_rows']+=point(p,[r for r in records(OUT/'V67_SHORT_HORIZON_RESULTS.csv') if r['region']==region])
        counts['event_rows']+=decisions(e,[r for r in records(OUT/'V67_EVENT_RESULTS.csv') if r['region']==region])
        counts['paired_intervals']+=boot(e,[r for r in records(OUT/'V67_EVENT_UNCERTAINTY.csv') if r['region']==region],'actual')
        intervals=[r for r in records(OUT/'V67_SHORT_UNCERTAINTY.csv') if r['region']==region]
        core=[r for r in intervals if 'delay' not in r['candidate']]
        counts['paired_intervals']+=boot(p,core,'y'); counts['delay_intervals_retained']+=len(intervals)-len(core)
    for arm in ('NONDEPLOYABLE_HEADROOM','ISSUED_BASELINES'):
        predictions=load(OUT/f'V67_{arm}_PREDICTIONS.csv')
        assert all(matched[key]==value for key,value in check_cases(predictions).items())
        counts['point_rows']+=point(predictions,records(OUT/f'V67_{arm}_RESULTS.csv'))
        counts['paired_intervals']+=boot(predictions,records(OUT/f'V67_{arm}_UNCERTAINTY.csv'),'y')
    result=dict(**counts,source_scope='2022–2023 development only',preserved_hashes=preservation,
                original_review_zip_sha256=source_hash,independent_read=False,wall_seconds=perf_counter()-start)
    verify_or_record(OUT/'V67_VERIFICATION.json',result); print(json.dumps(result),flush=True)


if __name__=='__main__':
    run()
