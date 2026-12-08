"""Predictor-only interval rehearsal on sealed input receipts, with explicit outages."""

from contextlib import closing
from datetime import UTC, datetime, timedelta
import argparse
import gc
import json
from math import isfinite
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib

from .contract import digest, utc
from .v6_surface_pilot import write_json
from .v6_surface_sources import HOUR
from .v67_short import history
from .v68_capture import append, capture, clock_ok, connect, seal_forecast, verify, digest as digest_bytes
from .v69_intervals import predict
from .v69_sources import OUT as V69
from .v70_sources import OUT


def confirmation():
    config=V69/'V69_INTERVAL_CONFIRMATION_PROTOCOL.json'; observed=digest(config)
    if observed!=config.with_suffix('.sha256').read_text('ascii').strip():raise ValueError('Frozen interval protocol changed')
    plan=json.loads(config.read_bytes()); path=V69/'V69_V68_INTERVAL_BUNDLE.joblib'
    if digest(path)!=plan['bundle_sha256']:raise ValueError('Frozen interval bundle changed')
    return plan,path,observed


def received(path,cutoff,now,sites):
    verify(path); observations={s:{} for s in sites}; index={}; latest={}
    with closing(sqlite3.connect(f'{Path(path).resolve().as_uri()}?mode=ro',uri=True)) as db:
        for seal,txt,body in db.execute('SELECT seal,record,body FROM chain ORDER BY seq'):
            r=json.loads(txt)
            if r.get('type')!='acquisition' or r['result']!='ok' or utc(r['received'])>now or not r['source'].startswith('aurn_'):continue
            actual=utc(r['received'])
            message=json.loads(body); site=message['site']; possible=set()
            if site not in observations or r['source']!='aurn_'+site:continue
            for value in message['rows']:
                start,end=map(utc,(value['start'],value['end'])); k=(site,end); v=value['value']
                if end>cutoff or end<cutoff-23*HOUR or end-start!=HOUR or end!=end.replace(minute=0,second=0,microsecond=0):continue
                if k in possible:raise ValueError('Duplicated interval in one provider vintage')
                possible.add(k)
                if k in latest and latest[k]>actual:continue
                latest[k]=actual
                if value['eligible'] is True and type(v) in (int,float) and isfinite(v):observations[site][end]=v; index[k]=seal
                else:observations[site].pop(end,None);index[k]=seal
    return observations,sorted(set(index.values()))


def predictions(bundle,observations,issue):
    roster=bundle['sites']; cut=issue-HOUR; supported={s:f for s in roster if (f:=history(observations[s],cut)) is not None}; report=[]
    for h in (1,3):
        data=[]
        for s,v in supported.items():
            neighbours=[w[0] for name,w in supported.items() if name!=s]; diff=sum(neighbours)/len(neighbours)-v[0] if neighbours else 0.
            data.append(dict(site=s,issue=issue,terminal=issue+h*HOUR,x=(*v,diff,len(neighbours))))
        ranges=predict(bundle,data,h) if data else {}; positions={r['site']:j for j,r in enumerate(data)}
        for s in roster:
            idx=positions.get(s); report.append(dict(site=s,horizon_h=h,present=idx is not None,
                bounds={n:[float(v) for v in x[idx]] for n,x in ranges.items()} if idx is not None else {},
                reason=None if idx is not None else 'frozen_history_support_failed'))
    return report


def record_outage(path,issue,now,check,model_hash,reason):
    state=clock_ok(now,check)
    if not issue-timedelta(minutes=2)<=now<=issue:raise ValueError('Outage ledger issue outside allowed seal window')
    with closing(connect(path)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        if any(json.loads(x[0]).get('issue')==issue.isoformat() for x in db.execute('SELECT record FROM chain')):raise ValueError('Issue already present')
        return append(db,dict(type='outage',issue=issue.isoformat(),sealed_at=now.isoformat(),clock=state,model_sha256=model_hash,sha256=None,reason=reason),None)


def rehearse(record=False):
    start=perf_counter(); rule=OUT/'V70_PROSPECTIVE_ISOLATION_PROTOCOL.json'
    if digest(rule)!=rule.with_suffix('.sha256').read_text('ascii').strip():raise ValueError('Rehearsal scope seal changed')
    plan,weights,identity=confirmation(); bundle=joblib.load(weights)
    issue=datetime(2027,1,8,6,tzinfo=UTC); tm=issue-timedelta(minutes=1); ck=dict(measured_at=tm,offset_seconds=.1)
    with TemporaryDirectory(prefix='airq-v70-fixtures-') as folder:
        base=Path(folder); journal=base/'interval.db'; separate=base/'regional.db'
        source=[]
        for j,s in enumerate(bundle['sites'][:-1]):
            rows=[dict(start=(issue-(i+1)*HOUR).isoformat(),end=(issue-i*HOUR).isoformat(),value=float(11+j+i%5),eligible=True) for i in range(1,27)]
            body=json.dumps(dict(site=s,rows=rows)).encode()
            source.append(capture(journal,'aurn_'+s,lambda:(body,200),ck,lambda:tm)['seal'])
        late=issue+timedelta(seconds=20); cb=dict(measured_at=late,offset_seconds=.1); s=bundle['sites'][-1]
        late_body=json.dumps(dict(site=s,rows=rows)).encode()
        data,inputs=received(journal,issue-HOUR,tm,bundle['sites']); assert sorted(source)==inputs and not data[s]
        p=predictions(bundle,data,issue); good=sum(r['present'] for r in p); missing=sum(not r['present'] for r in p)
        assert good==4 and missing==2
        content=json.dumps(dict(simulation=True,protocol_sha256=identity,rows=p),allow_nan=False).encode()
        seal_forecast(journal,issue,tm,ck,inputs,plan['bundle_sha256'],content)
        try:
            seal_forecast(journal,issue,tm,ck,inputs,plan['bundle_sha256'],content)
        except ValueError as exc:
            if str(exc)!='Forecast issue already sealed':raise
        else:
            raise ValueError('Fixture accepted a duplicate issue')
        capture(journal,'aurn_'+s,lambda:(late_body,200),cb,lambda:late)
        _, replay=received(journal,issue-HOUR,tm,bundle['sites']); assert replay==inputs
        future=issue+48*HOUR; when=future-timedelta(seconds=30); current=dict(measured_at=when,offset_seconds=.1)
        no_values,_=received(journal,future-HOUR,when,bundle['sites']); assert not any(r['present'] for r in predictions(bundle,no_values,future))
        outage=record_outage(journal,future,when,current,plan['bundle_sha256'],'no_eligible_frozen_history')
        # Separate namespace can record the same scheduled issue without overwriting or exposing interval inputs.
        simulated=record_outage(separate,issue,tm,ck,'0'*64,'point_design_no_registered_model_in_fixture')
        verify(journal,outage['seal']); verify(separate,simulated['seal']); assert simulated['seal']!=outage['seal']
        # The inherited SQLite receipt API commits on exit and leaves connection cleanup to GC.
        gc.collect()
    result=dict(seconds=perf_counter()-start,tests=dict(valid_site_lead_interval_rows=good,masked_site_lead_rows=missing,
        full_outage_sealed=True,late_receipt_rejected=True,duplicate_issue_rejected=True,separate_journal_verified=True),interval_protocol_sha256=identity,
        frozen_weights_sha256=plan['bundle_sha256'],live_calls=0,confirmation_targets_read=False)
    if record:write_json(OUT/'V70_PROSPECTIVE_REHEARSAL.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record',action='store_true')
    rehearse(parser.parse_args().record)
