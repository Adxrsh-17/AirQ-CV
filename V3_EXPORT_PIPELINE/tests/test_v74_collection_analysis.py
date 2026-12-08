from datetime import datetime, timedelta

import pytest

from V3_EXPORT_PIPELINE import v71_collection as collector
from V3_EXPORT_PIPELINE.v74_cadence import qualification_protocol
from V3_EXPORT_PIPELINE.v74_collection_analysis import Snapshot, accepted_snapshot, read_closed_capture, sealed, summarize

H=timedelta(hours=1)
Q=H/4
START=collector.START
BASE=START+8*H
CONFIG=qualification_protocol()['phase_screen']


def snap(slot,state,end,value=None,digest='a'*64):
    request=START+slot*collector.CADENCE
    return Snapshot(slot,request,request+timedelta(seconds=10),
                    {end:(state,digest)},{} if value is None else {end:value})


def test_missing_to_present_uses_prior_request_and_actual_receipt_for_bounds():
    end=BASE-Q
    s=[snap(16,'missing',end),snap(17,'eligible',end,17.)]
    result=summarize(s,START,START+12*H,CONFIG)
    assert result['consecutive_missing_to_eligible_brackets']==1
    assert result['bracket_lower_age_seconds']['p50']==900
    assert result['bracket_upper_age_seconds']['p50']==2710
    assert result['first_observed_age_seconds']['p50']==2710
    assert not result['actual_provider_publication_delay_identified']


def test_clock_gap_and_quality_mask_are_not_absence_proof():
    end=BASE-Q
    for history in ([snap(16,'missing',end),snap(18,'eligible',end,17.)],
                    [snap(16,'qc_masked',end),snap(17,'eligible',end,17.)]):
        result=summarize(history,START,START+12*H,CONFIG)
        assert result['consecutive_missing_to_eligible_brackets']==0
        assert result['seen_eligible_distinct']==1


def test_later_retraction_does_not_change_earlier_as_of_support():
    end=BASE-Q
    s=[snap(16,'eligible',end,17.),snap(17,'missing',end)]
    result=summarize(s,START,START+12*H,CONFIG)
    assert result['as_of_reporting_cutoffs'][30]['last_asof_eligible']==1
    assert result['as_of_reporting_cutoffs'][60]['last_asof_eligible']==0
    assert result['as_of_reporting_cutoffs'][60]['at_least_one_eligible_asof']==1
    assert result['latest_snapshot_eligible']==0


def test_deduplication_and_numeric_vs_provider_hash_revisions():
    end=BASE-Q
    s=[snap(16,'eligible',end,17.),snap(17,'eligible',end,17.,'b'*64),snap(18,'eligible',end,18.,'c'*64)]
    result=summarize(s,START,START+12*H,CONFIG)
    assert result['seen_eligible_distinct']==1
    assert result['snapshot_revisions']=={
        'eligible_overlap_pairs':2,'eligible_revision_digest_changes':2,'eligible_numeric_changes':1}
    assert result['as_of_reporting_cutoffs'][30]['right_censored_cutoff']==3


def test_receipt_before_stop_and_hash_mismatch_fail_closed(tmp_path):
    with pytest.raises(ValueError,match='capture to close'):
        read_closed_capture(tmp_path,collector.STOP-Q)
    f=tmp_path/'research.json'
    f.write_text('{}',encoding='utf-8')
    with pytest.raises(ValueError,match='digest'):
        sealed(f,'a'*64)


def test_all_expected_slots_have_explicit_masks(tmp_path):
    slot=16
    request=BASE
    data={'requested_utc':request.isoformat(),'received_utc':(request+timedelta(seconds=3)).isoformat(),
          'start_utc':(BASE-6*H).isoformat(),'stop_utc':BASE.isoformat(), 'clock_offset_seconds':0.,
          'body_count_complete':True,'route':collector.DATA_ROUTE, 'quarters':[]}
    with pytest.raises(ValueError,match='quarter receipt map'):
        accepted_snapshot(tmp_path,data,slot)


def test_accepts_finalizer_output_with_one_valid_snapshot(tmp_path,monkeypatch):
    for directory in ('claims','receipts','values'):
        (tmp_path/directory).mkdir()
    slot=16
    label=f'{slot:03d}.json'
    older=BASE-6*H
    accepted=BASE-Q
    masks=[{'end_utc':t.isoformat(),'start_utc':(t-Q).isoformat(),
            'status':'eligible' if t==accepted else 'missing',
            'revision_sha256':'a'*64 if t==accepted else None}
           for t in collector.endpoints(older)]
    collector.write(tmp_path/'claims'/'metadata.json',{'slot':slot})
    collector.write(tmp_path/'claims'/label,{'slot':slot})
    collector.write(tmp_path/'receipts'/'metadata.json',{'route':collector.META_ROUTE,'bytes':31,'sensor_verified':True})
    sha=collector.write(tmp_path/'values'/label,{'quarters_ug_m3':{accepted.isoformat():3.},'hourly_ug_m3':{}})
    collector.write(tmp_path/'receipts'/label,{
        'slot':slot,'issue_utc':BASE.isoformat(),'http_attempted':True,'status':'ok',
        'requested_utc':BASE.isoformat(),'received_utc':(BASE+timedelta(seconds=1)).isoformat(),
        'start_utc':older.isoformat(),'stop_utc':BASE.isoformat(),'clock_offset_seconds':0.,
        'route':collector.DATA_ROUTE,'body_count_complete':True,'bytes':804,
        'quarters':masks,'values_sha256':sha})
    class Closed(datetime):
        @classmethod
        def now(cls,tz=None):
            return collector.STOP+Q
    monkeypatch.setattr(collector,'datetime',Closed)
    monkeypatch.setattr(collector,'admitted_config',lambda base, seal: None)
    collector.finalize(tmp_path)
    final,_,items=read_closed_capture(tmp_path,collector.STOP+Q)
    assert final['actual_recorded_gets']==2 and len(items)==1 and items[0].values=={accepted:3.}
