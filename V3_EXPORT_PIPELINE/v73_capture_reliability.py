"""Implementation-only reliability adapter for the unchanged V71 capture protocol."""

import argparse
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from hashlib import file_digest, sha256
from http.client import HTTPException, IncompleteRead
import importlib.util
import json
from pathlib import Path
import os
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, build_opener


def collect_body(reply, limit):
    """Accumulate delivered bytes before any subsequent failing read."""
    body=bytearray()
    while len(body)<limit:
        size=min(limit-len(body),8192)
        try:
            chunk=reply.read1(size)
        except IncompleteRead as exc:
            body.extend(exc.partial[:size])
            return bytes(body),False
        except (OSError,HTTPException,URLError):
            return bytes(body),False
        if not chunk:return bytes(body),True
        body.extend(chunk[:size])
        if len(chunk)>size:return bytes(body),False
    return bytes(body),False


def bounded_fetch(collector,route,query,secret,cap):
    if (route,cap) not in ((collector.META_ROUTE,collector.META_LIMIT),(collector.DATA_ROUTE,collector.DATA_LIMIT)):
        raise ValueError('Request outside original collection scope')
    proof=dict(route=route,http_status=None,bytes=0,response_sha256=None,status='transport_failure',
               response_headers={},body_count_complete=False)
    request=Request('https://api.openaq.org/v3/'+route+'?'+urlencode(query),
                    headers={'X-API-Key':secret,'Accept-Encoding':'identity'},method='GET')
    when=datetime.now(UTC); data=None
    try:
        try:reply=build_opener(collector.RefuseRedirect()).open(request,timeout=12)
        except HTTPError as response:reply=response
        with reply:
            proof['http_status']=reply.code
            for key in ('ETag','Last-Modified','Date','Retry-After'):
                value=reply.headers.get(key,'')
                proof['response_headers'][key]=value if value and value.isascii() and len(value)<=128 and secret not in value else None
            if reply.headers.get('Content-Encoding','identity').lower()!='identity':
                proof['status']='unexpected_encoding'
            else:
                raw,complete=collect_body(reply,cap); declared=reply.headers.get('Content-Length')
                proof.update(bytes=len(raw),response_sha256=sha256(raw).hexdigest(),status='http_failure')
                if not complete or declared and int(declared)!=len(raw):
                    proof['status']='body_cap_partial_hash' if len(raw)>=cap else 'incomplete_response'
                else:
                    proof['body_count_complete']=True
                    if reply.code==200:
                        obj=json.loads(raw); count=(obj.get('meta') or {}).get('found'); rows=obj['results']
                        if not isinstance(rows,list):raise ValueError('Results absent')
                        if len(rows)>=100 or isinstance(count,str) or type(count) is int and count!=len(rows):
                            proof['status']='incomplete_page'
                        else:
                            proof['status']='ok'; data=obj
    except (OSError,ValueError,URLError,HTTPException,KeyError,AttributeError,TypeError):
        proof['status']='transport_or_schema_failure'
    proof.update(requested_utc=when.isoformat(),received_utc=datetime.now(UTC).isoformat())
    return data,proof


@contextmanager
def execution_lock(path):
    """Serialize polling and maintenance. The OS releases the lock after process death."""
    with path.open('a+b',buffering=0) as stream:
        if os.name=='nt':
            import msvcrt
            stream.seek(0)
            try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:
                yield False
                return
            try:yield True
            finally:
                stream.seek(0); msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            try:fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            try:yield True
            finally:fcntl.flock(stream.fileno(),fcntl.LOCK_UN)


def recover_finalize(collector,base):
    if collector.datetime.now(UTC)<collector.STOP:raise ValueError('Collection still open')
    if (base/'final.json').exists():return
    temp=base/'final.part'
    if temp.exists():
        if not temp.is_file() or temp.is_symlink():raise ValueError('Unsafe finalizer temporary file')
        with temp.open('rb') as stream:
            evidence=file_digest(stream,'sha256').hexdigest()
        receipt=base/f'final-recovery-{evidence}.json'
        if not receipt.exists():
            collector.write(receipt,dict(discarded_temporary_sha256=evidence,bytes=temp.stat().st_size,
                                         recovered_utc=datetime.now(UTC).isoformat()),claim=True)
        temp.unlink()
    collector.finalize(base)


def delegate(collector,base,mode,digest):
    if mode=='poll':
        collector.poll(base)
    elif mode=='finalize':
        recover_finalize(collector,base)
    else:
        if mode=='expire-values' and collector.datetime.now(UTC)>=collector.START+timedelta(days=30):
            try:recover_finalize(collector,base)
            except (ValueError,OSError):
                note=base/'maintenance-finalizer-incomplete.json'
                if not note.exists():
                    collector.write(note,dict(status='summary_unavailable_at_values_expiry'),claim=True)
        sys.argv=[sys.argv[0],mode,'--config-sha256',digest]
        collector.main()
        if mode=='expire-receipts':
            for p in base.glob('final-recovery-*.json'):
                if p.is_file():p.unlink()
            (base/'maintenance-finalizer-incomplete.json').unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('readiness','poll','finalize','expire-values','expire-receipts'))
    parser.add_argument('--config-sha256',required=True); parser.add_argument('--implementation-sha256',required=True)
    args=parser.parse_args(); base=(Path(os.environ['LOCALAPPDATA'])/'AirQAstra/V71-Arumbakkam-20261207')
    if not base.is_dir() or base.resolve()!=base or 'onedrive' in str(base).casefold():
        raise ValueError('Unsynced staging directory unavailable')
    raw=(base/'implementation_v73.json').read_bytes()
    if sha256(raw).hexdigest()!=args.implementation_sha256:raise ValueError('Implementation manifest seal differs')
    impl=json.loads(raw); original=base/'poll.py'
    files=((Path(__file__),impl['adapter_sha256']),(original,impl['original_collector_sha256']))
    if any(sha256(path.read_bytes()).hexdigest()!=expected for path,expected in files):
        raise ValueError('Scheduled implementation hashes differ')
    if impl['execution_sha256']!=args.config_sha256:raise ValueError('Original execution seal differs')
    spec=importlib.util.spec_from_file_location('original_v71_collector',original)
    collector=importlib.util.module_from_spec(spec); spec.loader.exec_module(collector)
    config=collector.admitted_config(base,args.config_sha256)
    if config['protocol_sha256']!=impl['protocol_sha256'] or collector.safe_base()!=base:
        raise ValueError('Original protocol or directory differs')
    space_available=collector.storage_ok(base)
    if not space_available and args.mode in ('poll','readiness','finalize'):
        raise ValueError('Staged storage gate failed')
    if args.mode=='readiness':
        proof=dict(passed=bool(collector.credential()) and collector.clock_check() is not None,
                   rehearsal_utc=datetime.now(UTC).isoformat(),open_aq_gets=0,
                   protocol_sha256=config['protocol_sha256'],implementation_sha256=args.implementation_sha256)
        collector.write(base/'readiness_v73.json',proof)
        if not proof['passed']:raise SystemExit(2)
        return
    with execution_lock(base/'runner.lock') as acquired:
        if acquired:
            collector.fetch=lambda route,query,key,cap:bounded_fetch(collector,route,query,key,cap)
            delegate(collector,base,args.mode,args.config_sha256)


if __name__=='__main__':main()
