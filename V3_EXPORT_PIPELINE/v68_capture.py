"""Local one-shot attempt receipts and immutable forecast sealing."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3


def digest(data):
    return sha256(data).hexdigest()


def checked_time(t):
    if t.utcoffset() is None:
        raise ValueError('Trusted recorder clock must include UTC offset')
    return t.astimezone(UTC)


def clock_ok(now,check):
    stamp=checked_time(check['measured_at'])
    if not timedelta(0)<=now-stamp<=timedelta(minutes=5) or not abs(check['offset_seconds'])<=2:
        raise ValueError('Clock verification is stale or outside tolerance')
    return dict(measured_at=stamp.isoformat(),offset_seconds=check['offset_seconds'])


def connect(path):
    db=sqlite3.connect(Path(path))
    db.execute('CREATE TABLE IF NOT EXISTS chain (seq INTEGER PRIMARY KEY, predecessor TEXT NOT NULL, seal TEXT UNIQUE NOT NULL, record TEXT NOT NULL, body BLOB)')
    return db


def append(db,row,body):
    previous=db.execute('SELECT seal FROM chain ORDER BY seq DESC LIMIT 1').fetchone()
    predecessor=previous[0] if previous else '0'*64
    text=json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False)
    seal=digest((predecessor+text).encode())
    db.execute('INSERT INTO chain(predecessor,seal,record,body) VALUES (?,?,?,?)',(predecessor,seal,text,body))
    return dict(row,seal=seal)


def capture(path,source,fetch,check,clock=lambda:datetime.now(UTC)):
    # The adapter owns the HTTP credentials. Only a stable source alias enters the journal.
    if not re.fullmatch(r'[A-Za-z0-9_.-]{1,64}',source): raise ValueError('Invalid source alias')
    first=checked_time(clock()); sync=clock_ok(first,check); body=None; metadata={}
    try:
        response=fetch()
        result,status=response[:2]
        if not isinstance(status,int) or not 100<=status<=599: raise ValueError('Invalid HTTP status')
        if len(response)==3:
            supplied=response[2]
            allowed={'station','sensor','interval_start','interval_end','cycle','valid','version','unit','quality'}
            if not isinstance(supplied,dict) or supplied.keys()-allowed or any(
                    type(x) is not str or not re.fullmatch(r'[A-Za-z0-9.:+_ /-]{1,80}',x) or '://' in x
                    for x in supplied.values()):
                raise ValueError('Unsafe or undeclared provider metadata')
            metadata=supplied
        elif len(response)!=2:
            raise ValueError('Invalid response contract')
        if 200<=status<300 and type(result) is bytes and 0<len(result)<=8_000_000:
            body=result
        reason='ok' if body else 'no_valid_body' if 200<=status<300 else 'http_failure'
    except TimeoutError:
        status=None; reason='timeout'
    except (OSError,ValueError):
        status=None; reason='adapter_failure'
    last=checked_time(clock())
    if last<first: raise ValueError('Recorder clock regressed during request')
    row=dict(type='acquisition',source=source,requested=first.isoformat(),received=last.isoformat(),clock=sync,status=status,
             result=reason,provider_metadata=metadata,sha256=digest(body) if body else None)
    with connect(path) as db:
        db.execute('BEGIN IMMEDIATE'); return append(db,row,body)


def seal_forecast(path,issue,now,check,inputs,model_sha,body):
    issue,now=map(checked_time,(issue,now)); sync=clock_ok(now,check)
    if (now>issue or issue-now>timedelta(minutes=2) or not re.fullmatch(r'[a-f0-9]{64}',model_sha) or not inputs
        or type(body) is not bytes or not 0<len(body)<=8_000_000):
        raise ValueError('Invalid or late forecast seal')
    with connect(path) as db:
        db.execute('BEGIN IMMEDIATE')
        for proof in sorted(set(inputs)):
            match=db.execute('SELECT record FROM chain WHERE seal=?',(proof,)).fetchone()
            r=json.loads(match[0]) if match else {}
            if (r.get('type')!='acquisition' or r.get('result')!='ok' or datetime.fromisoformat(r['received'])>now):
                raise ValueError('Input was unavailable at forecast sealing')
        for text, in db.execute('SELECT record FROM chain'):
            if json.loads(text).get('issue')==issue.isoformat(): raise ValueError('Forecast issue already sealed')
        return append(db,dict(type='forecast',issue=issue.isoformat(),sealed_at=now.isoformat(),clock=sync,
                             inputs=sorted(set(inputs)),model_sha256=model_sha,sha256=digest(body)),body)


def verify(path,expected_head=None):
    parent='0'*64; n=0
    with sqlite3.connect(f'{Path(path).resolve().as_uri()}?mode=ro',uri=True) as db:
        for predecessor,seal,encoded,body in db.execute('SELECT predecessor,seal,record,body FROM chain ORDER BY seq'):
            record=json.loads(encoded)
            if predecessor!=parent or digest((parent+encoded).encode())!=seal or (digest(body) if body else None)!=record['sha256']:
                raise ValueError('Capture chain or payload integrity differs')
            n+=1; parent=seal
    if expected_head is not None and parent!=expected_head: raise ValueError('Local journal differs from witnessed head')
    return dict(receipts=n,head=parent)
