"""Verify V6.5 predecessors, issue-time bounds and registered metric evidence."""

from collections import defaultdict
import json
from math import isclose, sqrt
from statistics import fmean, pstdev
from urllib.parse import parse_qs, urlsplit

import numpy as np

from .contract import ROOT, digest, utc
from .v6_observation_evidence import cache_index
from .v6_recovery_sources import OUT as V64
from .v6_recovery_verify import verify_delivery
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import HOUR
from .v6_uk_acquire import OUT as V63
from .v6_uk_benchmark import records
from .v6_uk_verify import ancestors
from .v65_common import CACHE, OUT, PROTOCOL, scope


def verify_metrics(prefix,old_targets):
    saved=records(OUT/f'UK_{prefix}_PREDICTIONS.csv')
    seen=set()
    for r in saved:
        issue=utc(r['issue_utc']); stop=utc(r['target_end_utc'])
        key=r['site'],stop
        if key in old_targets or stop!=issue+int(r['lead'])*HOUR or utc(r['history_latest_allowed_utc'])!=issue-3*HOUR:
            raise ValueError('Target overlap or history latency differs')
        seen.add((r['issue_utc'],r['site'],r['lead']))
    if len(seen)!=len(saved):
        raise ValueError('Duplicate validation keys')
    table=records(OUT/f'UK_{prefix}_METRICS.csv')
    event_table=records(OUT/f'UK_{prefix}_EVENTS.csv')
    intervals=records(OUT/f'UK_{prefix}_UNCERTAINTY.csv')

    def matched(row):
        return [r for r in saved if row['year'] in ('all',r['year']) and row['lead'] in ('all',r['lead'])]
    for report in table:
        group=matched(report)
        errors=[float(r[report['method']])-float(r['pm25']) for r in group]
        if len(group)!=int(report['n']) or not isclose(sqrt(fmean(e*e for e in errors)),float(report['RMSE']),abs_tol=1e-10):
            raise ValueError('Recalculated RMSE or mask differs')
        hit=0; false=0
        for r in group:
            predicted=float(r[report['method']])>=float(r['threshold_90'])
            hit+=predicted and r['actual_event']=='1'
            false+=predicted and r['actual_event']=='0'
        if (hit,false)!=(int(report['event_hits']),int(report['false_alarms'])):
            raise ValueError('Recalculated event decisions differ')
    for report in event_table:
        group=matched(report)
        brier=fmean((float(r[report['model']])-int(r['actual_event']))**2 for r in group)
        if not isclose(brier,float(report['brier']),abs_tol=1e-10):
            raise ValueError('Recalculated Brier score differs')
    for report in intervals:
        group=matched(report)
        month=defaultdict(list)
        for r in group:
            month[r['year'],r['season'],int(r['month'])].append(r)
        strata=defaultdict(list)
        for (year,season,_),block in sorted(month.items()):
            strata[year,season].append([sum((float(r[m])-float(r['pm25']))**2 for r in block)
                                        for m in (report['model'],report['reference'])])
        rng=np.random.default_rng(6301)
        simulations=np.zeros((4000,2))
        for blocks in strata.values():
            data=np.asarray(blocks)
            simulations+=data[rng.integers(0,len(data),size=(4000,len(data)))].sum(axis=1)
        bounds=np.quantile(1-simulations[:,0]/simulations[:,1],[.025,.975])
        if (len(month)!=int(report['n_month_year_blocks']) or
                not np.allclose(bounds,[float(report['skill_lower']),float(report['skill_upper'])],rtol=0,atol=1e-10)):
            raise ValueError('Recalculated paired interval differs')
    return dict(validation_rows=len(saved),metric_rows=len(table),event_rows=len(event_table),paired_intervals=len(intervals),
                verified_target_overlap_rows=0,verified_operational_monitor_vintage_rows=0)


def run():
    scope()
    registry=json.loads((ROOT/'V3A_EXPERIMENT_REGISTRY.json').read_bytes())
    preserved=ancestors()
    for key in ('v6_3_surface_development_benchmark','v6_4_surface_benchmark_recovery'):
        seal=registry[key]['artifacts_sha256']
        if any(digest(ROOT/p)!=h for p,h in seal.items()):
            raise ValueError('A predecessor artifact changed')
        preserved[key]=len(seal)
    zip_hash=digest(ROOT/'AIRQ_ASTRA_V6_INDEPENDENT_REVIEW.zip')
    if zip_hash!='6a001fb925883245f59c65f5c320c845df7b160acf5833a508bab93b58ac84b7':
        raise ValueError('Review ZIP changed')
    first=records(V63/'AIRQ_ASTRA_V6_3_UK_DATASET_MANIFEST.csv')
    extra=records(V64/'UK_2022_TRAINING_MANIFEST.csv')
    old_targets={(r['site'],utc(r['end_exclusive_utc'])) for r in first+extra}
    receipt=json.loads((OUT/'UK_CHEMISTRY_RECEIPTS.json').read_bytes())
    if len(receipt)!=48 or any(item['protocol_sha256']!=digest(PROTOCOL) for item in receipt):
        raise ValueError('The registered chemistry profiles changed')
    cache=cache_index(CACHE/'uk_gefs')
    check=verify_delivery(receipt,cache,cache)
    tail=[]
    for mode in ('DENSE','CHEMISTRY'):
        saved=records(OUT/f'UK_{mode}_PREDICTIONS.csv')
        methods=scope()['uk']['dense_models' if mode=='DENSE' else 'chemical_models']
        for lead in ('all','24','48','72'):
            group=[r for r in saved if lead in ('all',r['lead'])]
            high=[r for r in group if r['actual_event']=='1']
            tn=[float(r['pm25']) for r in group]
            for model in methods:
                preds=[float(r[model]) for r in group]
                tail.append(dict(panel=mode,lead=lead,model=model,n=len(group),events=len(high),
                    observed_sd=pstdev(tn),predicted_sd=pstdev(preds),observed_p99=float(np.quantile(tn,.99)),
                    predicted_p99=float(np.quantile(preds,.99)),observed_event_mean=fmean(float(r['pm25']) for r in high),
                    predicted_event_mean=fmean(float(r[model]) for r in high)))
    write_csv(OUT/'UK_TAIL_DIAGNOSTICS.csv',tail)
    tn=json.loads((OUT/'TN_SUPPLEMENT_EXECUTION.json').read_bytes())
    unopened=set()
    if tn['status']=='TRAINING_COVERAGE_GATE_FAILED':
        tn_scope=json.loads((OUT/'TN_CLOCK_ALIGNED_SUPPLEMENT.json').read_bytes())
        months={f"{tn_scope['validation_year']}-{m:02d}" for m in tn_scope['validation_months']}
        for line in (CACHE/'xkdr'/'requests.jsonl').read_text(encoding='utf-8').splitlines():
            url=json.loads(line)['url']
            start=parse_qs(urlsplit(url).query).get('start',[''])[0]
            if start[:7] in months:
                raise ValueError('Opened a supplementary validation month after failing the training gate')
        unopened=months
    result=dict(predecessors=preserved,review_zip_sha256=zip_hash,verified_gefs_messages=check,verified_gefs_cycles=len(receipt),
        uk={mode:verify_metrics(mode,old_targets) for mode in ('DENSE','CHEMISTRY')},unopened_tn_supplement_months=sorted(unopened),
        independent_cohort_reads=False)
    write_json(OUT/'V65_VERIFICATION.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    run()
