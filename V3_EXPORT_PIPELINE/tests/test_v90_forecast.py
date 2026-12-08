from datetime import datetime, timedelta, UTC

import pytest

from V3_EXPORT_PIPELINE.v90_forecast import match, score


def test_matched_phase_clock_respects_issue_delay():
    day = datetime(2025,7,3,tzinfo=UTC)
    when = {day+timedelta(hours=h):float(h) for h in (0,3,6,15,-9,-18)}
    plan = dict(issue_utc_hour=9,lead_hours=6,local_lags_hours_before_issue=[3,6,9,18,27],
                stations={'A':['north'],'B':['north']})
    r = match({'A':when,'B':when},[day],['A','B'],plan)[0]
    assert r['local'] == [6,3,0,-9,-18]
    assert r['peers']['B'] == [6,3,-9]
    assert r['y'] == 15
    with pytest.raises(ValueError, match='cutoff'):
        match({'A':when,'B':when},[day],['A','B'],dict(plan,local_lags_hours_before_issue=[1]))


def test_temporal_r_squared_removes_station_offset():
    r = [dict(site=s,day=str(d),y=y,regional_ridge=y+.5,candidate=y+b)
         for s,b in [('A',2),('B',-7)] for d,y in enumerate([1.,2.,3.])]
    assert score(r,'candidate')['temporal_anomaly_r2'] == 1
    assert score(r,'candidate')['mse_skill_vs_regional_ridge'] == -105
