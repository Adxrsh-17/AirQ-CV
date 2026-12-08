from datetime import datetime

from V3_EXPORT_PIPELINE.v92_availability import eligible_cutoff,window_audit


def test_hour_floor_delays_quarter_past_by_45_minutes():
    assert eligible_cutoff(datetime(2026,12,7,1,15)).hour==2
    assert eligible_cutoff(datetime(2026,12,7,1,0)).hour==1
    data = [dict(slot=i,status='ok',received_utc=f'2026-12-07T02:{minute}:04+00:00',
                 quarters=[dict(end_utc='2026-12-07T01:15:00+00:00',status=status)])
            for i,minute,status in [(4,'00','missing'),(5,'30','eligible')]]
    result = window_audit(data)
    assert result['by_structural_wait_minutes']=={45:1}
    assert result['first_in_window_success_but_no_return']==1
    assert result['first_admitted_after_first_success']['median_seconds']==1800
