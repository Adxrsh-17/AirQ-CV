"""Verify frozen predecessors and reconcile matched fresh development scores."""

from collections import defaultdict
from math import isclose
from statistics import fmean
from time import perf_counter
import json

from .contract import ROOT, digest, utc
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import HOUR
from .v6_uk_benchmark import records
from .v66_verify import verify_or_record
from .v68_benchmark import CAL_END, HALF, STOP
from .v68_inputs import OUT, scope
from .v68_pack_review import verify as verify_archive


def ap(items,method):
    buckets=defaultdict(list)
    for r in items: buckets[float(r[method])].append(r['event']=='True')
    total=sum(x for b in buckets.values() for x in b); hits=count=0; value=0.
    for key in sorted(buckets,reverse=True):
        events=sum(buckets[key]); hits+=events; count+=len(buckets[key]); value+=events/total*hits/count
    return value


def close(a,b):
    if not isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10): raise ValueError('Recomputed metric differs from receipt')


def run():
    start=perf_counter(); scope(); registry=json.loads((ROOT/'V3A_EXPERIMENT_REGISTRY.json').read_bytes()); hashes=0
    for k in ('v6_5_information_and_audit_recovery','v6_6_forecast_information_and_india_transfer','v6_7_predictability_and_short_horizon'):
        for p,h in registry[k]['artifacts_sha256'].items():
            if digest(ROOT/p)!=h: raise ValueError(f'Predecessor hash changed: {p}')
            hashes+=1
    old=verify_archive(ROOT/'AIRQ_ASTRA_V67_INDEPENDENT_REVIEW.zip'); new=verify_archive(ROOT/'AIRQ_ASTRA_V67_INDEPENDENT_REVIEW_CORRECTED.zip')
    assert all(new[n]==h for n,h in old.items())
    point=records(OUT/'V68_FRESH_PREDICTIONS.csv'); columns={}; outcomes=[]; intervals=[]
    for r in point:
        issue=utc(r['issue']); end=utc(r['terminal']); h=int(r['lead']); cut=utc(r['cutoff']); k=(r['site'],issue,h)
        assert k not in columns and CAL_END<=issue<STOP and end<=STOP and issue-cut==HOUR and end-issue==h*HOUR
        assert (float(r['y'])>float(r['threshold']))==(r['event']=='True')
        assert (float(r['persistence'])>float(r['threshold']))==(r['above_latest']=='True')
        columns[k]=r
    reported=records(OUT/'V68_TRANSITION_RESULTS.csv'); cases=defaultdict(list)
    for (_,issue,h),r in columns.items():
        fold='H1' if issue<HALF else 'H2'
        for cadence in (1,3):
            if issue.hour%cadence==0:
                cases[h,cadence,'all'].append(r); cases[h,cadence,fold].append(r)
    for r in reported:
        panel=cases[int(r['lead']),int(r['cadence']),r['fold']]; assert len(panel)==int(r['n']); name=r['method']
        close(r['ap'],ap(panel,name))
        if name!='latest_rank': close(r['brier'],fmean((float(p[name])-(p['event']=='True'))**2 for p in panel))
    for (lead,cadence,fold),panel in sorted(cases.items()):
        below=[r for r in panel if r['above_latest']=='False']
        for method in ('latest_cal','history_event','damped_event'):
            events=[r for r in below if r['event']=='True']; other=[r for r in panel if r['event']=='False']; a=method+'_alert'
            outcomes.append(dict(lead=lead,cadence=cadence,fold=fold,method=method,new_cases=len(events),brier_when_latest_below=fmean((float(r[method])-(r['event']=='True'))**2 for r in below),
                                 new_recall=fmean(r[a]=='True' for r in events),fpr=fmean(r[a]=='True' for r in other)))
    part=records(OUT/'V68_INTERVAL_RESULTS.csv'); days={'DJF':(12,1,2),'MAM':(3,4,5),'JJA':(6,7,8),'SON':(9,10,11)}
    for r in part:
        label=r['stratum']; m=r['method']; data=cases[int(r['lead']),1,label if label in ('H1','H2') else 'all']
        if label in ('events','nonevents'): data=[x for x in data if (x['event']=='True')==(label=='events')]
        if label in days: data=[x for x in data if utc(x['issue']).month in days[label]]
        assert len(data)==int(r['n']); terms=[]
        for x in data:
            lo,hi,y=(float(x[k]) for k in (m+'_lo',m+'_hi','y')); assert 0<=lo<=hi
            terms.append((lo<=y<=hi,hi-lo,hi-lo+10*max(lo-y,y-hi,0)))
        for k,t in zip(('coverage','width','winkler'),zip(*terms),strict=True): close(r[k],fmean(t))
        if label=='events' and m=='signed':
            intervals.append(dict(lead=r['lead'],events=len(data),point_bias=fmean(float(x['ar'])-float(x['y']) for x in data)))
    write_csv(OUT/'V68_TRANSITION_GATE_DETAIL.csv',outcomes); write_csv(OUT/'V68_PEAK_BIAS.csv',intervals)
    result=dict(predecessor_hashes=hashes,original_archive_members=len(old),corrected_archive_members=len(new)+1,matched_rows=len(point),
                event_metric_rows_reproduced=len(reported),interval_metric_rows_reproduced=len(part),seconds=perf_counter()-start,independent_targets=False)
    verify_or_record(OUT/'V68_VERIFICATION.json',result); print(json.dumps(result),flush=True)


if __name__=='__main__': run()
