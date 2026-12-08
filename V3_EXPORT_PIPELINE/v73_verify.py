"""Reconcile matched metrics and preservation seals without fitting or acquisition."""

from collections import defaultdict
import csv
from datetime import datetime, timedelta
import gzip
import json
from math import ceil, isclose, sqrt
from statistics import NormalDist, fmean, stdev
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score

from .contract import ROOT, digest
from .v6_surface_pilot import write_json
from .v6_uk_verify import ancestors
from .v70_prospective import confirmation
from .v73_native_state import FOLDS, OUT, PEER, SITE, TRANSFER, open_cache, verified_scope


def rows(path):
    reader=gzip.open if path.suffix=='.gz' else open
    with reader(path,'rt',newline='',encoding='utf-8') as stream:
        yield from csv.DictReader(stream)


def key(r):
    return r['fold'],r['scenario'],int(r['lead_min']),int(r['averaging_minutes'])


def close(observed,expected):
    if not isclose(float(observed),expected,rel_tol=1e-10,abs_tol=1e-10):
        raise ValueError('Reported value differs from matched evidence')


def planning_blocks(group,size,minimum_skill=.05):
    anchor=datetime.fromisoformat('2022-07-01T00:00:00+00:00')
    buckets=defaultdict(lambda:[0.,0.,0])
    for r in group:
        t=datetime.fromisoformat(r['issue'])
        y=float(r['y'])
        acc=buckets[(t-anchor).days//size]
        acc[0]+=(float(r['hourly_region'])-y)**2
        acc[1]+=(float(r['native_region'])-y)**2
        acc[2]+=1
    # Partial terminal blocks are omitted from the planning-only variance estimate.
    development_days=(datetime.fromisoformat('2023-01-01T00:00:00+00:00')-anchor).days
    reps=[v for i,v in buckets.items() if i<development_days//size]
    total_ref=fmean(ref for ref,_,_ in reps)
    influence=[(ref-new)/total_ref for ref,new,_ in reps]
    sd=stdev(influence)
    z=NormalDist().inv_cdf(.975)+NormalDist().inv_cdf(.8)
    needed=ceil((z*sd/minimum_skill)**2)
    larger=ceil((z*sd/.10)**2)
    return dict(block_days=size,development_blocks=len(reps),sd_pair_difference_in_reference_mse=sd,
                blocks_for_five_percentage_points=needed,days=needed*size,scheduled_origins=needed*size*48,
                blocks_for_ten_percentage_points=larger,days_for_ten_percentage_points=larger*size)


def verify_points(private):
    matched=defaultdict(list)
    splits={tag:(begin,end) for tag,_,begin,end in FOLDS}
    original=private/'V73_POINT_MATCHED.csv.gz'
    for r in rows(original):
        f,s,h,w=key(r)
        begin,end=splits[f]
        t,c,y=(datetime.fromisoformat(r[n]) for n in ('issue','cutoff','terminal'))
        receptor=TRANSFER if s=='manali_transfer_lag30' else SITE
        if not (begin<=t<=y<end and y-t==timedelta(minutes=h) and t.minute in (0,30)
                and t-c==timedelta(minutes=120 if s=='lag120' else 30)
                and (h>=w or h==0) and r['receptor']==receptor):
            raise ValueError('Point chronology, duration, or site differs')
        matched[key(r)].append(r)
    raw,_=open_cache()
    lookup={(*k,r['issue']):r for k,group in matched.items() for r in group}
    if len(lookup)!=sum(map(len,matched.values())):
        raise ValueError('Duplicate matched issue')
    for group in matched.values():
        for r in group:
            t=datetime.fromisoformat(r['terminal'])
            q=raw[r['receptor']]
            total=fmean(q[t-timedelta(minutes=u)] for u in range(0,int(r['averaging_minutes']),15))
            close(r['y'],total)
    peers=0
    for r in rows(private/'V73_LOCAL_CONTROL_MATCHED.csv.gz'):
        k=(*key(r),r['issue'])
        point=lookup[k]
        if 'native_ar_local' in point:
            raise ValueError('Duplicate correction')
        point['native_ar_local']=r['native_ar_local']
        peers+=1
    assert peers==len(lookup) and set(raw)=={SITE,PEER,TRANSFER}

    def metrics(path):
        count=0
        for r in rows(path):
            group=matched[key(r)]
            assert len(group)==int(r['n'])==int(r['origins'])
            y=[float(x['y']) for x in group]
            p=[float(x[r['method']]) for x in group]
            residual=[b-a for a,b in zip(y,p,strict=True)]
            anomaly=[a-float(x['calendar']) for x,a in zip(group,y,strict=True)]
            mse=fmean(v*v for v in residual)
            variance=float(np.var(y))
            ref=fmean((a-float(x['native_region']))**2 for x,a in zip(group,y,strict=True))
            definitions=dict(rmse=sqrt(mse),mae=fmean(map(abs,residual)),bias=fmean(residual),
                             r2=1-mse/variance,anomaly_r2=1-mse/float(np.var(anomaly)),mse_skill=1-mse/ref)
            for metric,value in definitions.items():
                close(r[metric],value)
            count+=1
        return count

    initial=metrics(OUT/'V73_POINT_RESULTS.csv')
    corrected=metrics(OUT/'V73_LOCAL_CONTROL_CORRECTION.csv')
    uncertainty=0
    for r in rows(OUT/'V73_POINT_UNCERTAINTY.csv'):
        group=[a for f in splits for a in matched[(f,r['scenario'],int(r['lead_min']),15)]]
        a,b=[sum((float(x[name])-float(x['y']))**2 for x in group) for name in (r['candidate'],r['reference'])]
        close(r['skill'],1-a/b)
        uncertainty+=1
    planner={}
    aligned={}
    for h in (15,60):
        group=[r for f in splits for r in matched[(f,'lag30',h,15)]]
        planner[str(h)]=[planning_blocks(group,size) for size in (7,14)]
        for f in splits:
            check=[]
            for r in matched[(f,'lag30',h,15)]:
                cut=datetime.fromisoformat(r['cutoff'])
                if cut.minute==30 and all(cut-timedelta(minutes=j) in raw[SITE] for j in (0,15,30,45)):
                    check.append(r)
            mses=[fmean((float(r[a])-float(r['y']))**2 for r in check)
                  for a in ('hourly_region','native_region','persistence')]
            aligned[f'{f}/{h}']=dict(n=len(check),hourly_ridge_rmse=sqrt(mses[0]),native_ridge_rmse=sqrt(mses[1]),
                                     persistence_rmse=sqrt(mses[2]),native_vs_hourly_mse_skill=1-mses[1]/mses[0])
    return dict(cases=len(lookup),metrics=initial,local_control_metrics=corrected,
                point_uncertainty=uncertainty,same_local_end_descriptive=aligned),planner


def verify_warning(private):
    matched=defaultdict(list)
    for r in rows(private/'V73_ONSET_MATCHED.csv.gz'):
        matched[r['fold'],int(r['lead_min'])].append(r)
    count=0
    for r in rows(OUT/'V73_ONSET_RESULTS.csv'):
        panel=matched[r['fold'],int(r['lead_min'])]
        actual=[a['y']=='True' for a in panel]
        p=[float(a[r['method']]) for a in panel]
        y=np.asarray(actual)
        alert=np.asarray([a[r['method']+'_alert']=='True' for a in panel])
        assert len(y)==int(r['n']) and y.sum()==int(r['positives'])
        assert (alert&y).sum()==int(r['tp']) and (alert&~y).sum()==int(r['fp'])
        close(r['brier'],fmean((s-t)**2 for s,t in zip(p,actual,strict=True)))
        close(r['ap'],float(average_precision_score(y,p)))
        count+=1
    return dict(cases=sum(map(len,matched.values())),metrics=count)


def verify_recovery(private):
    proof=json.loads((OUT/'V73_CADENCE_RECOVERY_EXECUTION.json').read_bytes())
    path=private/'V73_CADENCE_RECOVERY_MATCHED.csv.gz'
    assert digest(path)==proof['private_sha256']
    raw,_=open_cache()
    panels=defaultdict(list)
    dates={'A':(3,5),'B':(5,7)}
    for r in rows(path):
        start,end=dates[r['fold']]
        t,cut,target=[datetime.fromisoformat(r[x]) for x in ('issue','cutoff','terminal')]
        lead,delay=int(r['lead_min']),int(r['delay_min'])
        q=raw[r['site']]
        assert r['site'] in (PEER,TRANSFER) and start<=t.month<=target.month<end
        assert t-cut==timedelta(minutes=delay) and target-t==timedelta(minutes=lead) and cut.minute==30
        parts=[q[cut-timedelta(minutes=j)] for j in (0,15,30,45)]
        close(r['persistence'],parts[0])
        close(r['hourly_persistence'],fmean(parts))
        close(r['y'],q[target])
        panels[r['site'],r['fold'],r['delay_min'],r['lead_min']].append(r)
    count=0
    for r in rows(OUT/'V73_CADENCE_RECOVERY_RESULTS.csv'):
        panel=panels[r['site'],r['fold'],r['delay_min'],r['lead_min']]
        d=[float(x[r['method']])-float(x['y']) for x in panel]
        assert len({x['issue'] for x in panel})==len(panel)==int(r['n'])
        close(r['rmse'],sqrt(fmean(e*e for e in d)))
        close(r['mae'],fmean(map(abs,d)))
        count+=1
    totals=[r for (_,_,delay,h),vals in panels.items() if (delay,h)==('30','60') for r in vals]
    for r in rows(OUT/'V73_CADENCE_RECOVERY_UNCERTAINTY.csv'):
        a,b=[sum((float(x[k])-float(x['y']))**2 for x in totals) for k in ('native_region',r['reference'])]
        close(r['skill'],1-a/b)
    assert count==proof['metrics'] and sum(map(len,panels.values()))==proof['matched']
    return dict(cases=proof['matched'],metrics=count,private_bytes=proof['private_bytes'])


def run():
    start=perf_counter()
    private=verified_scope()
    execution=json.loads((OUT/'V73_EXECUTION.json').read_bytes())
    correction=json.loads((OUT/'V73_LOCAL_CONTROL_CORRECTION.json').read_bytes())
    files={**execution['private_sha256'],'V73_LOCAL_CONTROL_MATCHED.csv.gz':correction['corrected_private_sha256']}
    for file,sha in files.items():
        assert digest(private/file)==sha
    points,planner=verify_points(private)
    warning=verify_warning(private)
    recovery=verify_recovery(private)
    assert points['cases']==execution['validation_points'] and warning['cases']==execution['warning_cases']
    old=ancestors()
    registry=json.loads((ROOT/'V3A_EXPERIMENT_REGISTRY.json').read_bytes())
    count=0
    for name in registry:
        if name.startswith(('v6_3_', 'v6_4_', 'v6_5_', 'v6_6_', 'v6_7_', 'v6_8_', 'v6_9_', 'v7_0_', 'v7_1_', 'v7_2_')):
            for path,sha in registry[name].get('artifacts_sha256',{}).items():
                if digest(ROOT/path)!=sha:
                    raise ValueError(f'Predecessor SHA-256 differs for {path}')
                count+=1
    config,_,protocol=confirmation()
    payload=dict(point=points,warning=warning,cadence_recovery=recovery,
                 archive_only_planning_sensitivity=planner,predecessors=old,
                 additional_v63_to_v72_hashes=count,interval_protocol_sha256=protocol,
                 interval_bundle_sha256=config['bundle_sha256'],protected_targets_accessed=False,
                 matched_private_bytes=sum((private/f).stat().st_size for f in files)+recovery['private_bytes'],
                 verification_seconds=perf_counter()-start)
    path=OUT/'V73_VERIFICATION.json'
    if path.exists():
        saved=json.loads(path.read_bytes())
        if {k:v for k,v in saved.items() if k!='verification_seconds'}!={k:v for k,v in payload.items() if k!='verification_seconds'}:
            raise ValueError('Verification conflicts with the previous receipt')
    else:
        write_json(path,payload)
    print(json.dumps(payload),flush=True)


if __name__=='__main__':
    run()
