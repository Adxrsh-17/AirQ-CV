"""Exploratory season-stratified inference from frozen sparse predictions."""

from collections import defaultdict
import json

import numpy as np

from .contract import digest, utc
from .v6_surface_pilot import write_csv, write_json
from .v6_uk_benchmark import records
from .v67_short import OUT


def sparse_interval(rows, candidate, reference):
    month=defaultdict(lambda:np.zeros(2))
    for r in rows:
        t=utc(r['issue']); target=float(r['y'])
        month[t.month]+=[(float(r[name])-target)**2 for name in (candidate,reference)]
    strata=defaultdict(list)
    for m,value in sorted(month.items()): strata[(m%12)//3].append(value)
    rng=np.random.default_rng(6707); draws=np.zeros((2000,2)); total=np.zeros(2)
    for items in strata.values():
        data=np.array(items); total+=data.sum(0)
        draws+=data[rng.integers(0,len(data),size=(2000,len(data)))].sum(1)
    if min(map(len,strata.values()))<2 or np.any(draws[:,1]<=0) or not total[1]:
        raise ValueError('Sparse panel has no defensible resampling within at least one stratum')
    lo,hi=np.quantile(1-draws[:,0]/draws[:,1],[.025,.975])
    return dict(skill=float(1-total[0]/total[1]),lower95=float(lo),upper95=float(hi),blocks=len(month),season_strata=len(strata))


def run():
    protocol=OUT/'V67_SPARSE_UNCERTAINTY_SUPPLEMENT.json'
    if digest(protocol)!=protocol.with_suffix('.sha256').read_text(encoding='ascii').strip():
        raise ValueError('Sparse supplemental protocol seal changed')
    pins=json.loads((OUT/'V67_SPARSE_FROZEN_INPUTS.json').read_bytes())
    if any(digest(OUT/name)!=sha for name,sha in pins.items()):
        raise ValueError('Sparse original evidence seal changed')
    predictions=records(OUT/'V67_ISSUED_BASELINES_PREDICTIONS.csv')
    original=records(OUT/'V67_ISSUED_BASELINES_UNCERTAINTY.csv')
    adjusted=[]
    for row in original:
        if row['fold']!='all':
            continue
        keys={k:row[k] for k in ('panel','lead','candidate','reference')}
        panel=[x for x in predictions if x['panel']==row['panel'] and x['lead']==row['lead']]
        measurement=sparse_interval(panel,row['candidate'],row['reference'])
        if not np.isclose(measurement['skill'],float(row['skill']),rtol=0,atol=1e-10):
            raise ValueError('Sparse point skill differs from the original paired comparison')
        adjusted.append(dict(keys,**measurement))
    write_csv(OUT/'V67_ISSUED_EXPLORATORY_UNCERTAINTY.csv',adjusted)
    report=dict(intervals=len(adjusted),original_point_scores_preserved=True,fit_run=False)
    write_json(OUT/'V67_SPARSE_VERIFICATION.json',report); print(json.dumps(report),flush=True)


if __name__=='__main__':
    run()
