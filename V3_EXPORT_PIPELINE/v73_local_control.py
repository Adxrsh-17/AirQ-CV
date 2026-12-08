"""Correct only the peer-age field of the preregistered local V7.3 control."""

from collections import defaultdict
import csv
from datetime import datetime
import gzip
import json
from time import perf_counter

from threadpoolctl import threadpool_limits

from .contract import digest
from .v6_surface_pilot import write_csv, write_json
from .v67_short import score
from .v69_network import gzip_csv
from .v73_native_state import FOLDS, LEADS, OUT, PEER, SCENARIOS, SITE, T0, TRANSFER
from .v73_native_state import cases, fold_features, open_cache, point_predictions, verified_scope

import numpy as np


def run():
    if (OUT/'V73_LOCAL_CONTROL_CORRECTION.json').exists():
        raise FileExistsError('V7.3 control correction is sealed. Use v73_verify for read-only checks.')
    start=perf_counter()
    private=verified_scope()
    execution=json.loads((OUT/'V73_EXECUTION.json').read_bytes())
    original=private/'V73_POINT_MATCHED.csv.gz'
    assert digest(original)==execution['private_sha256'][original.name]
    support=defaultdict(dict)
    with gzip.open(original,'rt',newline='') as stream:
        for r in csv.DictReader(stream):
            key=r['fold'],r['scenario'],int(r['lead_min']),int(r['averaging_minutes'])
            t=datetime.fromisoformat(r['issue'])
            assert t not in support[key]
            support[key][t]=float(r['y']),float(r['native_region'])
    raw,_=open_cache()
    summaries=[]
    records=[]
    with threadpool_limits(limits=2):
        for tag,fit_end,begin,end in FOLDS:
            threshold=float(np.quantile([v for t,v in raw[SITE].items() if t<fit_end],.9))
            for scenario,lag,irregular in SCENARIOS:
                features,_=fold_features(raw[SITE],raw[PEER],SITE,scenario,lag,irregular,fit_end,threshold)
                transfer=None
                if scenario=='lag30':
                    transfer,_=fold_features(raw[TRANSFER],raw[SITE],TRANSFER,scenario,lag,False,fit_end,threshold)
                for lead,span in [(n,15) for n in LEADS]+[(n,60) for n in (60,180,360)]:
                    train=cases(features,raw[SITE],lead,span,T0,fit_end)
                    panels={scenario:cases(features,raw[SITE],lead,span,begin,end)}
                    if transfer is not None and span==15 and lead in (60,180):
                        panels['manali_transfer_lag30']=cases(transfer,raw[TRANSFER],lead,span,begin,end)
                    for name,rows in panels.items():
                        key=tag,name,lead,span
                        comparison=support.pop(key)
                        values=point_predictions(train,rows,['native_ar'])
                        assert set(comparison)=={r['issue'] for r in values}
                        for r in values:
                            y,reference=comparison[r['issue']]
                            assert r['y']==y
                            r['native_region']=reference
                            records.append(dict(fold=tag,scenario=name,lead_min=lead,averaging_minutes=span,
                                                issue=r['issue'],native_ar_local=r['native_ar']))
                        summaries.append(dict(fold=tag,scenario=name,lead_min=lead,averaging_minutes=span,
                                              method='native_ar_local',**score(values,'native_ar','native_region')))
    assert not support and len(records)==execution['validation_points']
    corrected=private/'V73_LOCAL_CONTROL_MATCHED.csv.gz'
    gzip_csv(corrected,records)
    write_csv(OUT/'V73_LOCAL_CONTROL_CORRECTION.csv',summaries)
    receipt=dict(status='CORRECTED_LOCAL_CONTROL_ONLY',seconds=perf_counter()-start,predictions=len(records),
                 original_method_interpretation='native_ar in the initial table includes peer age',
                 original_matched_sha256=digest(original),corrected_private_sha256=digest(corrected),
                 models_unchanged=['hourly_region','native_region','persistence','damped','robust','regular','onset','interval'],
                 openaq_requests=0)
    write_json(OUT/'V73_LOCAL_CONTROL_CORRECTION.json',receipt)
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    run()
