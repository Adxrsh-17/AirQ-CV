from datetime import UTC, datetime
from hashlib import sha256
from http.client import IncompleteRead
from pathlib import Path
import subprocess
import sys

import pytest

from V3_EXPORT_PIPELINE import v71_collection as original
from V3_EXPORT_PIPELINE import v73_capture_reliability as corrected


class Reply:
    code=200
    def __init__(self,chunks,headers=None):
        self.chunks=iter(chunks); self.headers=headers or {}; self.sizes=[]
    def __enter__(self):return self
    def __exit__(self,*_):return False
    def read1(self,n):
        self.sizes.append(n)
        data=next(self.chunks,b'')
        if isinstance(data,BaseException):raise data
        return data


@pytest.mark.parametrize(('failure','count'),[(TimeoutError(),4),(IncompleteRead(b'xy',20),6)])
def test_interrupted_count_and_digest_preserve_delivered_prefix(monkeypatch,failure,count):
    r=Reply([b'abcd',failure],{'Content-Length':'25','ETag':'local-fixture-secret'})
    sent=[]
    class Client:
        def open(self,req,timeout):
            sent.append(req); return r
    monkeypatch.setattr(corrected,'build_opener',lambda *_:Client())
    payload,proof=corrected.bounded_fetch(original,original.DATA_ROUTE,{},'local-fixture-secret',original.DATA_LIMIT)
    assert len(sent)==1 and proof['status']=='incomplete_response' and payload is None
    assert proof['bytes']==count and not proof['body_count_complete']
    assert proof['response_sha256']==sha256((b'abcdxy')[:count]).hexdigest()
    assert proof['response_headers']['ETag'] is None


def test_read_budget_is_strict_and_never_reprobes_on_cutoff():
    r=Reply([b'abcd',b'ef',b'would overshoot'])
    assert corrected.collect_body(r,6)==(b'abcdef',False)
    assert r.sizes==[6,2]


def test_short_clean_eof_with_larger_declared_length_is_incomplete(monkeypatch):
    r=Reply([b'{"results":[]}'],{'Content-Length':'400'})
    class Client:
        def open(self,req,timeout):return r
    monkeypatch.setattr(corrected,'build_opener',lambda *_:Client())
    payload,result=corrected.bounded_fetch(original,original.META_ROUTE,{},'fixture',original.META_LIMIT)
    assert payload is None and not result['body_count_complete'] and result['bytes']==14


def test_finalizer_recovers_stale_temp_without_replacing_finalized_results(tmp_path,monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls,zone):return original.STOP
    monkeypatch.setattr(original,'datetime',Clock)
    for name in ('claims','receipts','values'):(tmp_path/name).mkdir()
    temp=tmp_path/'final.part'; temp.write_bytes(b'interrupted')
    corrected.recover_finalize(original,tmp_path)
    target=tmp_path/'final.json'; snapshot=target.read_bytes()
    assert not temp.exists() and original.read(target)['scheduled_slots']==336
    assert list(tmp_path.glob('final-recovery-*.json'))
    temp.write_bytes(b'new stale file')
    corrected.recover_finalize(original,tmp_path)
    assert target.read_bytes()==snapshot


def test_finalizer_checks_stop_before_touching_stale_file(tmp_path,monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls,zone):return original.START
    monkeypatch.setattr(original,'datetime',Clock)
    t=tmp_path/'final.part'; t.write_text('keep')
    with pytest.raises(ValueError,match='still open'):
        corrected.recover_finalize(original,tmp_path)
    assert t.read_text()=='keep'


def test_lock_refuses_second_process_then_allows_restart(tmp_path):
    folder=str(tmp_path/'runner.lock')
    script='from pathlib import Path; import sys; from V3_EXPORT_PIPELINE.v73_capture_reliability import execution_lock; exec("with execution_lock(Path(sys.argv[1])) as ok:\\n print(int(ok))")'
    with corrected.execution_lock(Path(folder)) as locked:
        assert locked
        assert subprocess.check_output([sys.executable,'-c',script,folder],text=True).strip()=='0'
    assert subprocess.check_output([sys.executable,'-c',script,folder],text=True).strip()=='1'


def test_storage_gate_keeps_512kb_reserve_and_never_claims_when_full(tmp_path,monkeypatch):
    monkeypatch.setattr(original,'CAP',512_001)
    (tmp_path/'reserved').write_bytes(b'12')
    class Clock(datetime):
        @classmethod
        def now(cls,zone):return original.START
    monkeypatch.setattr(original,'datetime',Clock)
    assert not original.storage_ok(tmp_path)
    original.poll(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir())==['reserved']
