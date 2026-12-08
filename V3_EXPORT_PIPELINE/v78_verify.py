"""Recompute review metrics from matched predictions and verify protected-study receipts."""

from collections import defaultdict
import csv
from datetime import datetime, timedelta
from math import fsum, isclose, sqrt
import gzip
import json

from .contract import ROOT, digest
from .v76_ads import atomically, sealed_scope
from .v77_cams import OUT as V77
from .v78_acquisition import OUT

BENCHMARK='V78_BENCHMARK_PROTOCOL.json'


def rows(path):
    if path.suffix=='.gz':
        stream=gzip.open(path,'rt',encoding='utf-8',newline='')
    else:
        stream=path.open(encoding='utf-8-sig',newline='')
    with stream:
        return list(csv.DictReader(stream))


def near(actual,expected):
    if not isclose(actual,float(expected),rel_tol=1e-8,abs_tol=1e-9):
        raise ValueError('Stored French numerical evidence does not reproduce')


def review_metrics(directory):
    plan,_=sealed_scope(directory/BENCHMARK)
    metrics=rows(directory/'V78_BENCHMARK_RESULTS.csv')
    pairs=rows(directory/'V78_MATCHED_PREDICTIONS.csv.gz')
    by=defaultdict(list)
    primary=defaultdict(list)
    seen=set()
    for r in pairs:
        key=(r['fold'],r['fit_group'],r['issue'],r['site'],r['lead'])
        from datetime import UTC
        issue=datetime.fromisoformat(r['issue']+'T09:00:00').replace(tzinfo=UTC)
        if key in seen or datetime.fromisoformat(r['valid_end'])-issue!=timedelta(hours=int(r['lead'])):
            raise ValueError('Duplicated or misaligned forecast')
        seen.add(key)
        group=next(k for k,s in plan['groups'].items() if r['site'] in s)
        if r['fit_group']==group:
            raise ValueError('Geographic holdout leaked across fitting geography')
        labels=[group] if r['fit_group']!='all' else [group,r['site'],'all']
        for label in labels:
            by[r['fold'],r['lead'],r['fit_group'],label].append(r)
        if r['fit_group']=='all':
            primary[r['fold'],r['lead']].append(r)
    for metric in metrics:
        panel=by[metric['fold'],metric['lead_hours'],metric['fit_group'],metric['group']]
        method=metric['method']
        if len(panel)!=int(metric['n']):
            raise ValueError('Independent matched record count differs')
        y=[float(r['y']) for r in panel]
        error=[float(r[method])-v for r,v in zip(panel,y,strict=True)]
        event=[v>=float(r['alert_threshold']) for r,v in zip(panel,y,strict=True)]
        coverage=[float(r[method+'_lo'])<=v<=float(r[method+'_hi']) for r,v in zip(panel,y,strict=True)]
        n=len(y)
        if int(metric['events'])!=sum(event):
            raise ValueError('Independent event mask differs')
        near(fsum(abs(e) for e in error)/n,metric['MAE'])
        near(sqrt(fsum(e*e for e in error)/n),metric['RMSE'])
        near(fsum(error)/n,metric['bias'])
        near(sum(coverage)/n,metric['interval_90_coverage'])
        near(fsum((float(r[method+'_prob'])-p)**2 for r,p in zip(panel,event,strict=True))/n,metric['Brier'])
        mean=fsum(y)/n
        scoredenom=fsum((v-mean)**2 for v in y)
        if scoredenom:
            near(1-fsum(e*e for e in error)/scoredenom,metric['pooled_R2'])
    intervals=rows(directory/'V78_BENCHMARK_UNCERTAINTY.csv')
    for line in intervals:
        panel=primary[line['fold'],line['lead_hours']]
        mse=[]
        for m in (line['candidate'],line['control']):
            errors=defaultdict(list)
            for r in panel:
                errors[r['site']].append((float(r[m])-float(r['y']))**2)
            mse.append(fsum(fsum(v)/len(v) for v in errors.values())/len(errors))
        near(1-mse[0]/mse[1],line['MSE_skill'])
        if not float(line['simultaneous_low'])<=float(line['MSE_skill'])<=float(line['simultaneous_high']):
            raise ValueError('Family-wise interval does not bracket its point')
    return dict(metrics_reproduced=len(metrics),skill_points_reproduced=len(intervals),predictions=len(pairs),
                primary_pairs=sum(map(len,primary.values())))


def main():
    observations=review_metrics(OUT)
    previous=json.loads((OUT/'V78_PREDECESSOR_VERIFICATION.json').read_bytes())
    before=json.loads((V77/'V77_READONLY_CAPTURE_VERIFICATION.json').read_text('utf-8-sig'))
    now=json.loads((OUT/'V78_READONLY_CAPTURE_VERIFICATION.json').read_text('utf-8-sig'))
    keys=('tasks','authorized_protocol_sha256','budget_gets','budget_storage_bytes','sensor',
          'current_claims','current_poll_receipts','current_final_exists','openaq_requests_from_this_check')
    if any(before[k]!=now[k] for k in keys) or now['openaq_requests_from_this_check']!=0:
        raise ValueError('OpenAQ schedule, authorization, or request accounting differs')
    failed=json.loads((V77/'V77_FRENCH_BENCHMARK_VERIFICATION.json').read_bytes())
    if failed['status']!='FAIL_MATCHED_STATION_SUPPORT' or failed['fit_or_scoring']:
        raise ValueError('Original refusal to fit has changed')
    listing=[json.loads(p.read_bytes()) for pattern in ('V78_ADS_*.json','V78_EEA_*.json') for p in OUT.glob(pattern)
             if not p.name.endswith('LAST_POLL.json')]
    profile=json.loads((OUT/'V78_CHENNAI_PROFILE_QUALIFICATION.json').read_bytes())
    result=dict(**previous,**observations,additional_scientific_payload_bytes=sum(r.get('bytes',0) for r in listing)+profile['profile_bytes'],
                profile_fields=len(profile['fields']),profile_data_points=profile['profile_numeric_cells'],
                extra_OpenAQ_requests=0,protected_confirmation_targets_accessed=False,source_rights='EEA E1a and CAMS attributed study excerpts',
                original_gate_preserved=True,scheduled_tasks_verified=len(now['tasks']))
    atomically(OUT/'V78_VERIFICATION.json',result)
    print(json.dumps(result))


if __name__=='__main__':
    main()
