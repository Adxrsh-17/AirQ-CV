from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from V3_EXPORT_PIPELINE.v66_common import calendar
from V3_EXPORT_PIPELINE.v66_events import false_alarm_cutoff, ordered_calibration
from V3_EXPORT_PIPELINE.v66_history import temporal_features
from V3_EXPORT_PIPELINE.v66_hybrid import convex
from V3_EXPORT_PIPELINE.v66_india import geography, support
from V3_EXPORT_PIPELINE.v66_verify import verify_or_record
from V3_EXPORT_PIPELINE.v66_weather import issued_before


def test_issued_margin_includes_index():
    t=datetime(2023,1,4,tzinfo=UTC)
    r={'original_modified':'2023-01-03T23:30:00+00:00','index_modified':'2023-01-03T23:45:00+00:00'}
    assert issued_before(t,r)
    assert not issued_before(t,dict(r,index_modified='2023-01-03T23:45:01+00:00'))


def test_full_local_aligned_target_clock():
    c=calendar([2022],[9,10,11],3,25,30)
    assert len(c)==69 and c[-1].minute==30 and c[-1].month==11


def test_history_cutoff_drops_future_bins_and_censors_without_imputation():
    origin=datetime(2023,8,6,tzinfo=UTC)
    sample={origin-timedelta(hours=k):float(k) for k in range(175)}
    before=temporal_features(sample,origin,3)
    sample[origin-timedelta(hours=2)]=10_000.
    assert np.array_equal(temporal_features(sample,origin,3),before)
    assert before.shape==(24,) and before[0]==14.5
    assert temporal_features(sample,origin,3,phase=0) is not None


def test_event_threshold_handles_ties_and_purges_overlapping_calibration_targets():
    scores=np.array([.1]*8+[.9]*2)
    events=np.zeros(10,dtype=bool)
    assert (scores>=false_alarm_cutoff(scores,events)).sum()<=1
    start=datetime(2023,1,1,tzinfo=UTC)
    rows=[dict(issue_utc=(start+timedelta(days=i)).isoformat(),target_end_utc=(start+timedelta(days=i+3)).isoformat()) for i in range(20)]
    fit,cal=ordered_calibration(rows)
    assert len(cal)==5 and max(r['target_end_utc'] for r in fit)<=min(r['issue_utc'] for r in cal)


def test_geographic_role_keeps_coordinate_precision_away_from_boundary():
    assert geography(76.0)=='west'
    assert geography(76.7)=='east'
    assert geography(76.1)==geography(76.6)=='buffer'


def test_chemistry_weight_is_constrained_and_falls_back_with_no_variation():
    contrast=np.array([1.,2.])
    assert convex(contrast,-contrast)==0
    assert convex(contrast,2*contrast)==1
    assert convex(np.zeros(2),np.ones(2),prior=.3)==.3


def test_geographic_support_keeps_the_entire_planned_denominator():
    dates=calendar([2022],[9],3,4,30)
    out=support([{'site':'A','month':9,'issue_utc':dates[0].isoformat()}],dates,{'A','B'})
    assert out['scheduled_rows']==12 and out['rows']==1


def test_reverification_preserves_receipt_and_detects_different_findings(tmp_path):
    receipt = tmp_path / 'receipt.json'
    verify_or_record(receipt, {'metrics': 4, 'wall_seconds': 1.0})
    original = receipt.read_bytes()
    verify_or_record(receipt, {'metrics': 4, 'wall_seconds': 2.0})
    with pytest.raises(ValueError, match='differs'):
        verify_or_record(receipt, {'metrics': 5, 'wall_seconds': 2.0})
    assert receipt.read_bytes() == original
