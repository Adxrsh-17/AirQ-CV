"""Check forecast cases, evidence seals, and current tables without fitting or acquisition."""

from ast import literal_eval
from collections import defaultdict
from math import isclose, sqrt
from statistics import fmean
import csv
import gzip
import json
from time import perf_counter

from .contract import ROOT, digest, utc
from .v6_observation_evidence import cache_index
from .v6_surface_pilot import write_csv
from .v6_surface_sources import HOUR
from .v6_uk_benchmark import records
from .v6_uk_verify import ancestors
from .v66_verify import verify_or_record
from .v68_inputs import CACHE as EARLIER_CACHE
from .v68_verify import ap
from .v69_sources import CACHE, OUT, monitor, scope


def compare(a,b):
    if not isclose(float(a),b,rel_tol=1e-10,abs_tol=1e-10): raise ValueError('V6.9 recomputed metric differs')


def unzip(name):
    with gzip.open(OUT/f'V69_{name}.csv.gz','rt',newline='',encoding='utf-8') as file:
        return list(csv.DictReader(file))


def run():
    t=perf_counter(); s=scope(); registry=json.loads((ROOT/'V3A_EXPERIMENT_REGISTRY.json').read_bytes())
    earlier=ancestors(); retained=sum(earlier.values())
    for key in [x for x in registry if x.startswith(('v6_3_', 'v6_4_', 'v6_5_', 'v6_6_', 'v6_7_', 'v6_8_'))]:
        for p,h in registry[key]['artifacts_sha256'].items():
            if digest(ROOT/p)!=h: raise ValueError(f'Predecessor artifact changed: {p}')
            retained+=1
    proof=json.loads((OUT/'V69_WIND_MANIFEST.json').read_bytes()); weather=cache_index(CACHE/'wind')|cache_index(EARLIER_CACHE/'wind')
    n=0
    for r in proof['receipts']:
        if r['status']!='VERIFIED': continue
        issue,cycle=utc(r['issue']),utc(r['cycle']); assert issue-cycle==6*HOUR
        for record in r['receipts'].values():
            assert all((issue-utc(record[k])).total_seconds()>=900 for k in ('original_modified','index_modified'))
            for v in record['fields'].values(): assert digest(weather[v['sha']][0])==v['sha']; n+=1
    obs,_,_=monitor(); limits={r['id'] for r in s['roster']}; predictions=unzip('REGIONAL_PREDICTIONS'); event=unzip('EVENT_PREDICTIONS'); indexed={}; concentration=defaultdict(list); events=defaultdict(list)
    key=lambda r:(r['issue'],r['site'],r['lead'])
    for r in predictions:
        q=key(r); i,e,c=map(utc,(r['issue'],r['terminal'],r['cutoff']))
        assert q not in indexed and r['site'] in limits and i.year==2021 and e-i==int(r['lead'])*HOUR and i-c==HOUR
        assert obs[r['site']][e]==float(r['y'])
        indexed[q]=r['y']; concentration[r['lead'],'all'].append(r); concentration[r['lead'],'H1' if i.month<7 else 'H2'].append(r)
    for r in event:
        assert indexed[key(r)]==r['y'] and (r['event']=='True')==(float(r['y'])>float(r['threshold']))
        events[r['lead'],'all'].append(r); events[r['lead'],'H1' if utc(r['issue']).month<7 else 'H2'].append(r)
    assert len({key(r) for r in event})==len(event)==len(indexed)
    results=records(OUT/'V69_CONCENTRATION_RESULTS.csv'); issues=records(OUT/'V69_EVENT_RESULTS.csv'); weather_rows=records(OUT/'V69_TRANSPORT_PREDICTABILITY_RESULTS.csv')
    for row in results:
        r=concentration[row['lead'],row['fold']]; assert len(r)==int(row['n']); compare(row['rmse'],sqrt(fmean((float(x[row['method']])-float(x['y']))**2 for x in r)))
    for row in issues:
        r=events[row['lead'],row['fold']]; assert len(r)==int(row['n']); compare(row['ap'],ap(r,row['method']))
        if row['method']!='latest_rank': compare(row['brier'],fmean((float(x[row['method']])-(x['event']=='True'))**2 for x in r))
    w=unzip('TRANSPORT_PREDICTIONS') if weather_rows and 'method' in weather_rows[0] else []
    for r in w:
        assert indexed[key(r)]==r['y']
        for method in ('directed','same_age','reverse','latest_distance'):
            if r[method+'_age']: assert float(r[method+'_age'])>=0
    for row in weather_rows:
        if not w: break
        q=[r for r in w if r['lead']==row['lead']]; assert len(q)==int(row['n']); compare(row['rmse'],sqrt(fmean((float(x[row['method']])-float(x['y']))**2 for x in q)))
    area=[]
    for h in ('1','3','6'):
        for bracket in ('0','1-2','3-5'):
            def strata(row):
                c=literal_eval(row['regional'])[1]
                return '0' if c==0 else '1-2' if c<=2 else '3-5'
            p=[x for x in concentration[h,'all'] if strata(x)==bracket]
            if p:
                loss=[fmean((float(r[a])-float(r['y']))**2 for r in p) for a in ('regional_pm','ar')]
                area.append(dict(lead=h,available_peers=bracket,n=len(p),regional_mse_skill=1-loss[0]/loss[1]))
    write_csv(OUT/'V69_DENSITY_STRATA.csv',area)
    conf=OUT/'V69_INTERVAL_CONFIRMATION_PROTOCOL.json'; plan=json.loads(conf.read_bytes())
    assert digest(conf)==conf.with_suffix('.sha256').read_text().strip() and plan['bundle_sha256']==digest(OUT/'V69_V68_INTERVAL_BUNDLE.joblib')
    result=dict(seconds=perf_counter()-t,predecessor_hashes=retained,weather_message_hashes=n,matched_cases=len(predictions),
                concentration_rows=len(results),event_metric_rows=len(issues),transport_metric_rows=len(weather_rows),
                interval_bundle_seal_verified=True,confirmation_targets_read=False)
    verify_or_record(OUT/'V69_VERIFICATION.json',result); print(json.dumps(result),flush=True)


if __name__=='__main__': run()
