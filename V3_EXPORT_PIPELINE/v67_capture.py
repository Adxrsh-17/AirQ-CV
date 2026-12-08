"""One-shot local availability recorder with synthetic-testable fetch adapters."""

from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path
import sqlite3


def capture(database, source, kind, fetch, now=None):
    """Record the time a bounded response finished arriving, including revisions.

    The caller supplies an already-approved adapter returning bytes and an
    allowlisted metadata dictionary. The archive stays local and uses no
    credentials or access URLs in its rows. Scheduling is external.
    """
    now = now or (lambda: datetime.now(UTC))
    start = now()
    body, metadata = fetch()
    obtained = now()
    if start.utcoffset() is None or obtained.utcoffset() is None or obtained < start:
        raise ValueError('Invalid recorder UTC clock')
    if kind not in ('monitor', 'forecast') or not source or type(body) is not bytes or not body or len(body)>8_000_000:
        raise ValueError('Invalid or unbounded response for capture')
    allowed = {'provider_record_id','station_or_cycle','interval_start','interval_end','init','valid','version','etag','last_modified','data_status','unit','http_status'}
    if not isinstance(metadata,dict) or metadata.keys()-allowed:
        raise ValueError('Receipt fields exceed the metadata allowlist')
    receipt=dict(source=source,kind=kind,request_utc=start.astimezone(UTC).isoformat(),received_utc=obtained.astimezone(UTC).isoformat(),
                 bytes=len(body),sha256=sha256(body).hexdigest(),provider_metadata=metadata)
    content=receipt['sha256']; encoded=json.dumps(receipt,sort_keys=True,separators=(',',':'),allow_nan=False)
    seal=sha256(encoded.encode()).hexdigest(); database=Path(database)
    with sqlite3.connect(database) as db:
        db.execute('CREATE TABLE IF NOT EXISTS bodies (sha256 TEXT PRIMARY KEY, body BLOB NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS receipts (id TEXT PRIMARY KEY, content_sha256 TEXT NOT NULL, receipt TEXT NOT NULL)')
        db.execute('INSERT OR IGNORE INTO bodies VALUES (?,?)',(content,body))
        db.execute('INSERT OR IGNORE INTO receipts VALUES (?,?,?)',(seal,content,encoded))
    return dict(receipt,receipt_id=seal)


def verify(database):
    with sqlite3.connect(f'{Path(database).resolve().as_uri()}?mode=ro',uri=True) as db:
        records=db.execute('SELECT id,content_sha256,receipt,body FROM receipts LEFT JOIN bodies ON content_sha256=sha256')
        count=0
        for identity,content,document,body in records:
            receipt=json.loads(document)
            if (body is None or sha256(body).hexdigest()!=content or receipt['sha256']!=content or
                receipt['bytes']!=len(body) or sha256(document.encode()).hexdigest()!=identity):
                raise ValueError('Snapshot body or receipt changed')
            count+=1
    return count
