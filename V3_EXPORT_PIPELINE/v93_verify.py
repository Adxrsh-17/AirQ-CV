"""Reconstruct compact calibration evidence and independently verify saved results."""

from collections import defaultdict
from math import isclose,sqrt
from statistics import mean
from time import perf_counter

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .contract import ROOT,digest
from .v76_ads import atomically,sealed_scope
from .v78_roster import write_csv
from .v84_verify import REGISTRY,table
from .v90_ads import load
from .v90_forecast import PROTOCOL
from .v91_verify import verify_metrics
from .v92_verify import PHASE as P92,OUT as V92,check as previous,independent_data
from .v93_forecast import OUT,RULES,archived_stations,complete,endpoint,episodes,schedule,xmatrix

PHASE='v9_3_matched_no2_and_receipt_proposal'


def calibration_evidence():
    start=perf_counter()
    plan,pin=sealed_scope(RULES)
    source,_=sealed_scope(PROTOCOL)
    config=plan['cohort']
    sites=tuple(config['sites'])
    observations,_=archived_stations(config,source)
    saved=table(OUT/'V93_PREDICTIONS.csv')
    outputs=[]
    summaries={}
    for h in plan['horizons']:
        frames={k:complete(observations,schedule(period,h),source,h,plan['simulated_delays_minutes'])
                for k,period in dict(fit=config['fit'],calibration=config['calibration'],**config['folds']).items()}
        train,cal=frames['fit'],frames['calibration']
        with threadpool_limits(limits=1):
            model=make_pipeline(StandardScaler(), Ridge(alpha=15))
            model.fit(xmatrix(train,sites,60,'regional_dense',1.),[r['y'] for r in train])
            errors=np.array([r['y'] for r in cal])-model.predict(xmatrix(cal,sites,60,'regional_dense',1.))
        q90={s:float(np.quantile([r['y'] for r in train if r['site']==s],.9)) for s in sites}
        lo,hi=map(float,np.quantile(errors,[.05,.95]))
        summaries[h]=dict(fit_rows=len(train),calibration_rows=len(cal),train_site_p90=q90,residual_lo=lo,residual_hi=hi)
        indexed={(fold,r['day'],r['site']):r for fold in config['folds'] for r in frames[fold]}
        for row in saved:
            if int(row['lead'])!=h or row['delay']!='60':
                continue
            r=indexed[row['fold'],row['day'],row['site']]
            if float(row['y'])!=r['y']:
                raise ValueError('Stored forecast and original label differ')
            risk,high,onset,issue_high=endpoint(r['recent'][1],r['recent'][2],r['y'],q90[r['site']])
            forecast=float(row['regional_dense'])
            outputs.append(dict(lead=h,fold=row['fold'],site=r['site'],day=r['day'],y=r['y'],point=forecast,
                                high=high,risk=risk,onset=onset,issue_high=issue_high,lo=forecast+lo,hi=forecast+hi))
    write_csv(OUT/'V93_PEAK_INTERVAL_EVIDENCE.csv',outputs)
    atomically(OUT/'V93_PEAK_CALIBRATION_VERIFICATION.json',
               dict(protocol_sha256=pin,calibration=summaries,candidate_refits=0,reference_refits=2,
                    source_requests=0,elapsed_seconds=perf_counter()-start))


def concentration_metrics(rows, method):
    obs=[float(r['y']) for r in rows]
    e=[float(r[method])-y for r,y in zip(rows,obs,strict=True)]
    loose=mean(obs)
    station=defaultdict(list)
    for r,y,err in zip(rows,obs,e,strict=True):
        station[r['site']].append((y,err))
    within,within_e=0.,0.
    for values in station.values():
        local=mean(x[0] for x in values)
        offset=mean(x[1] for x in values)
        within+=sum((y-local)**2 for y,_ in values)
        within_e+=sum((z-offset)**2 for _,z in values)
    mse=mean(x*x for x in e)
    ref=mean((float(r['regional_dense'])-y)**2 for r,y in zip(rows,obs,strict=True))
    return dict(rows=len(rows),mae_ug_m3=mean(abs(x) for x in e),rmse_ug_m3=sqrt(mse),
                pooled_r2=1-mse/mean((y-loose)**2 for y in obs),temporal_anomaly_r2=1-within_e/within,
                mse_skill_vs_regional_ridge=1-mse/ref)


def numeric():
    cfg,_=sealed_scope(RULES)
    plan=cfg['cohort']
    primary=table(OUT/'V93_PREDICTIONS.csv')
    held=table(OUT/'V93_HOLDOUT_PREDICTIONS.csv')
    by=defaultdict(dict)
    days={(f,h):{d.date().isoformat() for d in schedule(a,h)} for f,a in plan['folds'].items() for h in cfg['horizons']}
    for r in primary+held:
        h=int(r['lead'])
        who=r.get('panel','chronology')
        key=who,h,r['fold'],int(r.get('delay','60'))
        ident=r['site'],r['day']
        if ident in by[key] or r['day'] not in days[r['fold'],h] or r['site'] not in plan['sites']:
            raise ValueError('Chronology or station mask differs')
        by[key][ident]=r
    verified=0
    for r in table(OUT/'V93_METRICS.csv'):
        rows=list(by[r['panel'],int(r['lead']),r['fold'],int(r['delay'])].values())
        expect=concentration_metrics(rows,r['method'])
        if any(not isclose(value,float(r[k]),abs_tol=1e-11) for k,value in expect.items()):
            raise ValueError('Independent concentration metric differs')
        verified+=1
    comparisons=table(OUT/'V93_UNCERTAINTY.csv')
    for item in comparisons:
        key=item['cohort'],int(item['lead']),item['fold']
        a,b=item['candidate'],item['baseline']
        candidate=by[*key,int(item['delay'])]
        if '_delay_' in b:
            b,d=b.split('_delay_')
            control=by[*key,int(d)]
        else:
            control=candidate
        if candidate.keys()!=control.keys() or any(candidate[k]['y']!=control[k]['y'] for k in candidate):
            raise ValueError('Expected exact paired cases')
        error=lambda rows,field:sum((float(r[field])-float(r['y']))**2 for r in rows.values())
        estimate=1-error(candidate,a)/error(control,b)
        if not isclose(float(item['skill']),estimate,abs_tol=1e-11):
            raise ValueError('Independent temporal-block skill point differs')
    tail=table(OUT/'V93_PEAK_INTERVAL_EVIDENCE.csv')
    tail_rows=table(OUT/'V93_PEAK_INTERVAL_METRICS.csv')
    episode_check={(r['lead'],r['split']):r for r in table(OUT/'V93_WARNING_SUPPORT.csv')}
    def high(r):
        return r['high']=='True'
    def covered(r):
        return float(r['lo'])<=float(r['y'])<=float(r['hi'])
    for r in tail_rows:
        rows=[x for x in tail if x['lead']==r['lead'] and x['fold']==r['fold']]
        highs=[x for x in rows if high(x)]
        count=episodes([dict(x,risk=x['risk']=='True',onset=x['onset']=='True') for x in rows])
        if (count!=int(episode_check[r['lead'],r['fold']]['episode_blocks'])
                or len(highs)!=int(r['high_n']) or not isclose(mean(covered(x) for x in highs),float(r['high_coverage90']),
                                                             abs_tol=1e-11)):
            raise ValueError('Warning support or interval coverage differs')
    return dict(main_rows=len(primary),holdout_rows=len(held),independent_metrics=verified,paired_points=len(comparisons),
                checked_interval_folds=len(tail_rows),matched_interval_evidence=len(tail))


def check():
    older=previous()
    entry=load(REGISTRY)[P92]
    manifest=V92/'V92_ARTIFACT_MANIFEST.json'
    if digest(manifest)!=entry['manifest_sha256'] or load(manifest)!=entry['artifacts_sha256']:
        raise ValueError('V9.2 integrity seal differs')
    for filename,expected in entry['artifacts_sha256'].items():
        if digest(ROOT/filename)!=expected:
            raise ValueError('V9.2 predecessor changed '+filename)
    scope=load(OUT/'V93_AVAILABILITY_VERIFICATION.json')
    collector=load(OUT/'V93_COLLECTOR.json')
    result=load(OUT/'V93_EXECUTION.json')
    _,pin=sealed_scope(RULES)
    if (scope['chennai_native_sha256']!=older['unexecuted_native_proposal_sha256'] or scope['data_requests']
            or collector['additional_gets'] or collector['hash_mismatches'] or collector['scheduler_modifications']
            or result['configuration_sha256']!=pin or result['protected_targets'] or result['data_requests']):
        raise ValueError('Custody or source scope differs')
    return dict(predecessor_entries=older['predecessor_entries']+len(entry['artifacts_sha256']),
                frozen_v5_2_seals=older['frozen_v5_2_entries'],protected_protocol_sha256=older['protected_protocol_sha256'],
                scientific_verification=numeric(),protected_reads=0,research_data_requests=0,additional_openaq=0)


def register():
    proof=check()
    atomically(OUT/'V93_VERIFICATION.json',proof)
    paths=[p for p in OUT.rglob('*') if p.is_file() and p.name not in
           ('V93_ARTIFACT_MANIFEST.json','V93_REVIEW_VERIFICATION.json')]
    paths.extend((ROOT/'V3_EXPORT_PIPELINE').glob('v93_*.py'))
    paths.extend((ROOT/'V3_EXPORT_PIPELINE/tests').glob('test_v93_*.py'))
    paths.append(ROOT/'docs/adr/052_v93_matched_short_lead_competition.md')
    entries={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(paths)}
    artifact=OUT/'V93_ARTIFACT_MANIFEST.json'
    atomically(artifact,entries)
    registry=load(REGISTRY)
    state=dict(status='NO_SAME_AVAILABILITY_PROMOTION_WARNING_SUPPORT_FAILED',
               directory=OUT.relative_to(ROOT).as_posix(),artifacts_sha256=entries,manifest_sha256=digest(artifact))
    if PHASE in registry and registry[PHASE]!=state:
        raise ValueError('V9.3 seal differs')
    if PHASE not in registry:
        registry[PHASE]=state
        atomically(REGISTRY,registry)
    return len(entries)


if __name__=='__main__':
    import argparse,json
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',nargs='?',default='verify',choices=('verify','numerics','register','evidence'))
    mode=cli.parse_args().mode
    if mode=='evidence':
        calibration_evidence()
    elif mode=='numerics':
        print(json.dumps(dict(v93=numeric(),v92=independent_data(),v91=verify_metrics('V91_FRESH'))))
    else:
        print(register() if mode=='register' else check())
