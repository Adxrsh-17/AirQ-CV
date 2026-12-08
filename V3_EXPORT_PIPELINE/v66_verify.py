"""Check source, masks and saved V6.6 metrics without acquiring or refitting."""

from collections import defaultdict
from datetime import timedelta
import json
from math import isclose, sqrt
from statistics import fmean
from time import perf_counter
from xml.etree import ElementTree as ET

import numpy as np

from .contract import ROOT, digest, utc
from .v6_observation_evidence import cache_index
from .v6_recovery_sources import eligible
from .v6_recovery_verify import source_hash
from .v6_surface_pilot import write_json
from .v6_surface_sources import HOUR
from .v6_uk_benchmark import records
from .v6_uk_verify import ancestors
from .v66_common import CACHE, OUT, PROTOCOL, scope


def chosen_metrics(rows,report):
    return [r for r in rows if report.get('fold','all') in ('all',r['fold']) and report['lead'] in ('all',r['lead'])
            and ('event' not in report or report['event']==r['event'])]


def close(a,b):
    if not isclose(float(a),float(b),abs_tol=1e-10,rel_tol=0):
        raise ValueError('A saved numerical metric differed in independent recalculation')


def point(rows,table):
    for metric in table:
        subset=chosen_metrics(rows,metric); method=metric['method']
        assert len(subset)==int(metric['n'])
        err=[float(r[method])-float(r['pm25']) for r in subset]
        close(sqrt(fmean(e**2 for e in err)),metric['RMSE'])
        close(fmean(map(abs,err)),metric['MAE'])
        close(fmean(err),metric['bias'])
    return len(table)


def bootstrap(rows,table,kind='daily'):
    for metric in table:
        s=chosen_metrics(rows,metric); b=defaultdict(lambda:defaultdict(lambda:[0.,0.]))
        for r in s:
            stamp=utc(r['issue_utc']); group=(r['season'],) if kind=='early' else (stamp.year,stamp.month)
            key=stamp.month if kind=='early' else (stamp.day-(3 if kind=='india' else 6))//7
            y=float(r['actual_event'] if 'event' in metric else r['pm25'])
            b[group][key][0]+=(float(r[metric['candidate']])-y)**2
            b[group][key][1]+=(float(r[metric['reference']])-y)**2
        pcg=np.random.default_rng(6607); sums=np.zeros((4000,2)); original=np.zeros(2); n=0
        for outer in sorted(b):
            a=np.array([b[outer][inner] for inner in sorted(b[outer])]); n+=len(a); original+=a.sum(0)
            counts=pcg.integers(0,len(a),size=(4000,len(a)))
            sums+=a[counts].sum(1)
        low,high=np.quantile(1-sums[:,0]/sums[:,1],[.025,.975])
        assert int(metric['blocks'])==n
        for a,bound in ((1-original[0]/original[1],metric['skill']),(low,metric['lower']),(high,metric['upper'])):
            close(a,bound)
    return len(table)


def probabilities(rows,table):
    for metric in table:
        subset=chosen_metrics(rows,metric); method=metric['model']
        assert len(subset)==int(metric['n'])
        y=[int(r['actual_event']) for r in subset]; p=[float(r[method]) for r in subset]
        close(fmean((a-b)**2 for a,b in zip(p,y,strict=True)),metric['brier'])
        if any(y):
            groups=defaultdict(list)
            for pval,label in zip(p,y,strict=True):
                groups[pval].append(label)
            n=events=0; ap=0.
            for key in sorted(groups,reverse=True):
                labels=groups[key]; tp=sum(labels); n+=len(labels); events+=tp
                ap+=tp/sum(y)*events/n
            close(ap,metric['AP'])
    return len(table)


def weather_messages():
    checked=0
    source=cache_index(CACHE/'gfs')
    receipts=json.loads((OUT/'UK_ISSUED_WEATHER_RECEIPTS.json').read_bytes())
    for r in receipts:
        if 'error' in r:
            continue
        i,c=utc(r['issue']),utc(r['cycle']); assert i-c==6*HOUR and r['protocol_sha']==digest(PROTOCOL)
        path=source_hash(source,r['catalogue_sha256'],r['catalogue_url'])
        xml=ET.fromstring(path.read_bytes()); nodes={}
        for x in xml.findall('{*}Contents'):
            nodes[x.findtext('{*}Key')]=dict(etag=x.findtext('{*}ETag'),size=int(x.findtext('{*}Size')),last_modified=utc(x.findtext('{*}LastModified')))
        original,index=eligible(c,i-timedelta(minutes=15),nodes,r['url'].split('.com/',1)[1])
        assert original['etag']==r['etag'] and index['etag']==r['index_etag']
        source_hash(source,r['index_sha256'],r['url']+'.idx')
        for part in r['fields'].values():
            p=source_hash(source,part['sha256'],r['url'])
            lo,hi=part['byte_range']; assert p.stat().st_size==hi-lo+1
            checked+=1
    return checked


def verify_or_record(path, result):
    if not path.exists():
        write_json(path, result)
        return
    saved = json.loads(path.read_bytes())
    expected = {name: value for name, value in result.items() if name != 'wall_seconds'}
    actual = {name: value for name, value in saved.items() if name != 'wall_seconds'}
    if actual != expected:
        raise ValueError('Saved V6.6 verification receipt differs from the checked evidence')


def run():
    start=perf_counter(); scope()
    registry=json.loads((ROOT/'V3A_EXPERIMENT_REGISTRY.json').read_bytes())
    retained=ancestors()
    for key in ('v6_3_surface_development_benchmark','v6_4_surface_benchmark_recovery','v6_5_information_and_audit_recovery'):
        files=registry[key]['artifacts_sha256']; assert all(digest(ROOT/p)==h for p,h in files.items()); retained[key]=len(files)
    sealed=(OUT/'CUPIG_PUBLISHED_2023_LOCATIONS.csv',OUT/'INDIA_LOCATION_AND_CLOCK_PROTOCOL.json',OUT/'UK_HYBRID_HEAD_PROTOCOL.json',OUT/'CUPIG_TRAINING_QUALITY_SUPPLEMENT.json')
    assert all(digest(p)==p.with_suffix('.sha256').read_text(encoding='ascii').strip() for p in sealed)
    proof=digest(ROOT/'AIRQ_ASTRA_V6_INDEPENDENT_REVIEW.zip'); assert proof=='6a001fb925883245f59c65f5c320c845df7b160acf5833a508bab93b58ac84b7'
    info=records(OUT/'UK_HISTORY_PREDICTIONS.csv'); events=records(OUT/'UK_EVENTS_PREDICTIONS.csv')
    indexed={(r['issue_utc'],r['site'],r['lead']):r for r in info}
    assert len(indexed)==len(info)
    for r in info:
        i=utc(r['issue_utc']); assert i.year==2023 and utc(r['issue_cutoff'])==i-3*HOUR and utc(r['target_end_utc'])==i+int(r['lead'])*HOUR
    for r in events:
        src=indexed[r['issue_utc'],r['site'],r['lead']]; assert src['pm25']==r['pm25']
        assert float(r['q10'])<=float(r['q50'])<=float(r['q90'])
    assert len({(r['issue_utc'],r['site'],r['lead'],r['event']) for r in events})==3*len(info)
    p=point(info,records(OUT/'UK_HISTORY.csv')); intervals=bootstrap(info,records(OUT/'UK_HISTORY_UNCERTAINTY.csv'))
    b=probabilities(events,records(OUT/'UK_EVENTS_METRICS.csv')); intervals+=bootstrap(events,records(OUT/'UK_EVENTS_UNCERTAINTY.csv'))
    hybrid=OUT/'UK_HYBRID_PREDICTIONS.csv'
    if hybrid.is_file():
        rows=records(hybrid)
        assert all(utc(r['issue_utc']).year==2023 and utc(r['issue_utc']).day in (4,6) for r in rows)
        p+=point(rows,records(OUT/'UK_HYBRID_METRICS.csv')); intervals+=bootstrap(rows,records(OUT/'UK_HYBRID_UNCERTAINTY.csv'),'early')
    india=json.loads((OUT/'INDIA_EXECUTION.json').read_bytes()); assert india['independent_reads']==india['princeton_promoted_rows']==0
    india['cupig_quality']=json.loads((OUT/'CUPIG_TRAINING_QUALITY_EXECUTION.json').read_bytes())
    assert not india['cupig_quality']['independent_cohort_access']
    for arm,tag in [('cupig','CUPIG_LOCATION_TRANSFER'),('xkdr_arumbakkam','XKDR_ARUMBAKKAM'),('cupig_quality','CUPIG_QUALITY_TRANSFER')]:
        if india[arm]['scored_rows']==0:
            continue
        rows=records(CACHE/(tag+'_PRIVATE_POINT_PREDICTIONS.csv')); ev=records(CACHE/(tag+'_PRIVATE_EVENT_PREDICTIONS.csv'))
        p+=point(rows,records(OUT/(tag+'_METRICS.csv'))); b+=probabilities(ev,records(OUT/(tag+'_EVENTS.csv')))
        intervals+=bootstrap(rows,records(OUT/(tag+'_UNCERTAINTY.csv')),'india')
        intervals+=bootstrap(ev,records(OUT/(tag+'_EVENTS_UNCERTAINTY.csv')),'india')
    result=dict(seals_preserved=retained,original_review_zip_sha256=proof,weather_message_hashes_checked=weather_messages(),
        point_metrics_recomputed=p,event_rows_recomputed=b,paired_intervals_recomputed=intervals,
        verified_operational_history_rows=0,independent_cohort_reads=False,wall_seconds=perf_counter()-start)
    verify_or_record(OUT/'V66_VERIFICATION.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    run()
