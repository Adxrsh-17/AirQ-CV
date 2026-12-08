from datetime import UTC, datetime, timedelta, timezone

import pytest

from V3_EXPORT_PIPELINE import v71_collection as capture


def trial(end, value=5., flag=False, zone=capture.IST):
    def stamps(t):return dict(utc=t.isoformat(),local=t.astimezone(timezone(zone)).isoformat())
    return dict(value=value,flagInfo={'hasFlags':flag},parameter={'name':'pm25','units':'µg/m³'},
                period={'datetimeFrom':stamps(end-capture.QUARTER),'datetimeTo':stamps(end),'interval':'00:15:00'})


def test_schedule_admits_exact_336_distinct_slots_and_has_an_exclusive_stop():
    expected=list(range(336))
    assert [capture.slot_of(capture.START+i*capture.CADENCE) for i in expected]==expected
    assert capture.slot_of(capture.START-timedelta(seconds=1)) is None
    assert capture.slot_of(capture.START+timedelta(minutes=4)) is None
    assert capture.slot_of(capture.STOP) is None


def test_exact_quarters_are_masked_before_hourly_average_and_revision_hashes():
    start=capture.START; qs=[trial(start+i*capture.QUARTER,value=i) for i in range(1,5)]; payload={'results':qs}
    status,valid,n=capture.quarter_rows(payload,start)
    assert n==0 and len(status)==24 and sum(q['status']=='eligible' for q in status)==4
    assert capture.complete_hour_values(valid,start)=={(start+capture.HOUR).isoformat():2.5}
    assert len({q['revision_sha256'] for q in status if q['status']=='eligible'})==4
    status2,fail,_=capture.quarter_rows({'results':qs+[qs[0]]},start)
    assert status2[0]['status']=='duplicate' and not capture.complete_hour_values(fail,start)
    invalid=trial(start+capture.QUARTER,zone=timedelta(hours=5))
    assert capture.quarter_rows({'results':[invalid]},start)[0][0]['status']=='schema_or_clock_masked'


def test_future_binding_failure_and_duplicate_invocation_do_not_retry(tmp_path,monkeypatch):
    for name in ('claims','receipts','values'):(tmp_path/name).mkdir()
    class Clock(datetime):
        now_=capture.START

        @classmethod
        def now(cls, zone):return cls.now_

    monkeypatch.setattr(capture,'datetime',Clock)
    monkeypatch.setattr(capture,'clock_check',lambda:0.)
    monkeypatch.setattr(capture,'credential',lambda:'fixture')
    routes=[]
    def fetch(route,query,key,cap):
        routes.append(route)
        return None,dict(route=route,status='http_failure',http_status=500,bytes=0)
    monkeypatch.setattr(capture,'fetch',fetch)
    capture.poll(tmp_path); capture.poll(tmp_path)
    Clock.now_+=capture.CADENCE; capture.poll(tmp_path)
    assert routes==[capture.META_ROUTE]
    assert capture.read(tmp_path/'receipts/001.json')['status']=='binding_unavailable_or_slot_expired'


def test_finalizer_counts_unlaunched_slots_without_fetching(tmp_path,monkeypatch):
    for name in ('claims','receipts','values'):(tmp_path/name).mkdir()
    class Clock(datetime):
        @classmethod
        def now(cls, zone):return capture.STOP

    monkeypatch.setattr(capture,'datetime',Clock)
    capture.finalize(tmp_path)
    result=capture.read(tmp_path/'final.json')
    assert result['post_warmup_hours']==144 and result['right_censored_cutoffs']==2
    assert result['poll_status']=={'no_task_receipt':336} and result['actual_recorded_gets']==0 and not result['gate_passed']


def test_o_exclusive_claim_is_durable_and_unique(tmp_path):
    path=tmp_path/'slot.json'; capture.write(path,{'slot':1},claim=True)
    with pytest.raises(FileExistsError):capture.write(path,{'slot':2},claim=True)
    assert capture.read(path)=={'slot':1}
