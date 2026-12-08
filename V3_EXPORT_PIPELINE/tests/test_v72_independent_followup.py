from datetime import UTC, datetime, timedelta
from http.client import IncompleteRead

import pytest

from V3_EXPORT_PIPELINE import v71_collection as installed
from V3_EXPORT_PIPELINE.v72_diagnostics import alarm_runs, block_range, proportions
from V3_EXPORT_PIPELINE.v72_native import aggregate, read_native
from V3_EXPORT_PIPELINE.v72_native_benchmark import PEER, RECEPTOR, development_issue, predictor


class Clock(datetime):
    stamp=installed.START

    @classmethod
    def now(cls, zone):
        return cls.stamp


def test_all_scheduled_claims_bound_gets_with_restarts(tmp_path,monkeypatch):
    for name in ('claims','receipts','values'):(tmp_path/name).mkdir()
    calls=[]

    def fetch(route, query, key, ceiling):
        calls.append((route,query))
        payload={'results':[{'id':installed.SENSOR,'parameter':{'name':'pm25','units':'µg/m³'}}]} if route==installed.META_ROUTE else {'results':[]}
        return payload,dict(route=route,status='ok',http_status=200,bytes=200,requested_utc=Clock.stamp.isoformat(),
                            received_utc=(Clock.stamp+timedelta(seconds=2)).isoformat())

    monkeypatch.setattr(installed,'datetime',Clock)
    monkeypatch.setattr(installed,'fetch',fetch)
    monkeypatch.setattr(installed,'credential',lambda:'offline_test_only')
    monkeypatch.setattr(installed,'clock_check',lambda:0.)
    # Exercise the temporal and exclusive-file budget, with disk/ACL verified separately on the installed host.
    monkeypatch.setattr(installed,'storage_ok',lambda _:True)
    for slot in range(336):
        Clock.stamp=installed.START+slot*installed.CADENCE
        installed.poll(tmp_path)
        installed.poll(tmp_path)
    Clock.stamp=installed.STOP
    installed.poll(tmp_path)
    assert len(calls)==337 and sum(route==installed.META_ROUTE for route,_ in calls)==1
    assert all(installed.ts(q['datetime_to'])-installed.ts(q['datetime_from'])==6*installed.HOUR for _,q in calls[1:])
    installed.finalize(tmp_path)
    summary=installed.read(tmp_path/'final.json')
    assert summary['actual_recorded_gets']==337 and summary['complete_hours']==0
    assert summary['scheduled_slots']==336 and summary['attempt_reservations_upper_bound']==337


def snapshot(slot, available, update='a'):
    asked=installed.START+slot*installed.CADENCE
    stop=asked.replace(minute=0); start=stop-6*installed.HOUR
    first=installed.START+installed.HOUR
    quarters=[dict(end_utc=t.isoformat(),status='eligible' if available and first-installed.HOUR<t<=first else 'missing',
                   revision_sha256=update if available and first-installed.HOUR<t<=first else None) for t in installed.endpoints(start)]
    return dict(slot=slot,status='ok',requested_utc=asked.isoformat(),received_utc=(asked+timedelta(seconds=1)).isoformat(),
                start_utc=start.isoformat(),stop_utc=stop.isoformat(),quarters=quarters)


def test_asof_first_snapshot_does_not_move_after_revision(tmp_path,monkeypatch):
    monkeypatch.setattr(installed,'datetime',Clock)
    Clock.stamp=installed.STOP
    for name in ('claims','receipts','values'):(tmp_path/name).mkdir()
    # Onset at 01:00. Empty 01:00 delivery, complete 01:30, revised 02:00 then absent 02:30.
    for x in (snapshot(2,False),snapshot(3,True),snapshot(4,True,'revision'),snapshot(5,False)):
        installed.write(tmp_path/'receipts'/f"{x['slot']:03d}.json",x)
    installed.finalize(tmp_path); final=installed.read(tmp_path/'final.json')
    first=final['hours'][0]
    assert first['observed_by_cutoff'] and first['first_complete_receipt_utc'].endswith('01:30:01+00:00')
    assert first['lower_bound_utc'].endswith('01:00:00+00:00') and final['bracketed_hours']==1
    assert final['snapshot_status_revisions']['eligible_to_eligible']==4


def test_reproduced_finalizer_interruption_leaves_retry_blocked(tmp_path,monkeypatch):
    monkeypatch.setattr(installed,'datetime',Clock); Clock.stamp=installed.STOP
    for name in ('claims','receipts','values'):(tmp_path/name).mkdir()
    (tmp_path/'final.part').write_bytes(b'partial')
    with pytest.raises(FileExistsError):
        installed.finalize(tmp_path)
    assert not (tmp_path/'final.json').exists()


def test_reproduced_partial_http_body_records_zero_measured_bytes(monkeypatch):
    class Broken:
        code=200
        headers={}
        def __enter__(self):return self
        def __exit__(self,*_):return False
        def read(self,_):raise IncompleteRead(b'already-received',50)

    class Client:
        def open(self,*_,**__):return Broken()

    monkeypatch.setattr(installed,'build_opener',lambda *_:Client())
    payload,proof=installed.fetch(installed.DATA_ROUTE,{},'fixture',200000)
    assert payload is None and proof['status']=='transport_or_schema_failure' and proof['bytes']==0


def test_missed_snapshot_is_not_a_lower_publication_bound(tmp_path,monkeypatch):
    monkeypatch.setattr(installed,'datetime',Clock); Clock.stamp=installed.STOP
    for name in ('claims','receipts','values'):(tmp_path/name).mkdir()
    for x in (snapshot(2,False),snapshot(4,True)):
        installed.write(tmp_path/'receipts'/f"{x['slot']:03d}.json",x)
    installed.finalize(tmp_path)
    first=installed.read(tmp_path/'final.json')['hours'][0]
    assert first['lower_bound_utc'] is None
    assert not first['first_captured_by_cutoff']  # Response arrives one second after cutoff.


def test_alert_runs_preserve_false_alerts_and_break_at_missing_origin():
    base=datetime(2019,1,1,tzinfo=UTC)
    rows=[dict(issue=(base+i*timedelta(hours=1)).isoformat(),site='A',regional='0.4',
               regional_alert='True',onset_window=str(i==1)) for i in (0,1,3)]
    assert proportions(rows,'regional')['fp']==2
    assert [r['hits'] for r in alarm_runs(rows,'regional')]==[1,0]


def test_paired_block_resampling_keeps_common_case_support():
    first=datetime(2019,1,1,tzinfo=UTC)
    panel=[(first+i*timedelta(days=1),1.,2.) for i in range(30)]
    result=block_range(panel,7,draws=200)
    assert result['occupied_blocks']==5
    assert result['lo']==result['hi']==result['skill']==.5


def test_native_start_clock_and_all_four_eligible_quarters():
    csv='Timestamp,PM2.5 (µg/m³)\n2022-01-01 00:00:00,1\n2022-01-01 00:15:00,2\n2022-01-01 00:30:00,3\n2022-01-01 00:45:00,4\n'
    q,flags,n=read_native(csv.encode('cp1252'),2022)
    _,hourly,changing=aggregate(q,timedelta(minutes=15))
    assert not flags and n==4 and changing==1
    assert hourly=={datetime(2021,12,31,19,30,tzinfo=UTC):2.5}
    assert not aggregate(q,timedelta())[1]


def test_native_dynamics_ignore_quarters_after_simulated_cutoff():
    i=datetime(2023,2,2,6,30,tzinfo=UTC)
    q={i+timedelta(minutes=15*j):float(j%13) for j in range(-120,2)}
    h={i-timedelta(hours=j):1. for j in range(24)}
    net={RECEPTOR:(q,h),PEER:({},h)}
    before=predictor(net,i,30,10.)
    q[i-timedelta(minutes=15)]=10**6
    assert before==predictor(net,i,30,10.)
    assert not development_issue(datetime(2023,3,31,23,30,tzinfo=UTC),datetime(2023,4,1,0,30,tzinfo=UTC))
