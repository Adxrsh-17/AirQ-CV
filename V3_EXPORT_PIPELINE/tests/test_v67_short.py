from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from V3_EXPORT_PIPELINE.v67_capture import capture, verify
from V3_EXPORT_PIPELINE.v67_short import chronological, history, paired, panel
from V3_EXPORT_PIPELINE.v67_sources import geos_parse, isd_parse
from V3_EXPORT_PIPELINE.v67_sparse_inference import sparse_interval


def test_short_targets_are_terminal_hour_and_history_excludes_recent_values():
    issue=datetime(2023,1,2,tzinfo=UTC)
    h=timedelta(hours=1)
    hours={issue-j*h:2. for j in range(1,26)}
    hours.update({issue:90.,issue+h:42.,issue+3*h:7.})
    rows=panel({'s':hours},[issue],1)
    assert {r['lead']:r['y'] for r in rows}=={1:42.,3:7.}
    assert all(r['x'][0]==2. and r['cutoff']==issue-h for r in rows)
    assert history({issue:4.},issue) is None


def test_chronology_and_paired_blocks_keep_cross_site_rows_together():
    before=datetime(2023,1,4,tzinfo=UTC)
    h=timedelta(hours=1)
    items=[dict(issue=before-h,terminal=before,lead=1),dict(issue=before,terminal=before+h,lead=1)]
    assert chronological(items,before,before+2*h,1)==(items[:1],items[1:])
    cases=[dict(issue=before,y=0.,ar=1.,damped=2.),dict(issue=before,y=1.,ar=2.,damped=3.)]
    result=paired(cases,'ar','damped')
    assert result['blocks']==1 and np.isclose(result['skill'],.75)


def test_observed_wind_matches_target_interval_and_honors_qc():
    demo=b'STATION,NAME,LATITUDE,LONGITUDE,DATE,WND,TMP,DEW\n123,TEST,50.0,-1.0,2022-01-03T06:20:00,"270,1,N,0050,1","+0100,1","+0080,1"\n123,TEST,50.0,-1.0,2022-01-03T06:50:00,"270,2,N,0060,1","+0160,1","+0080,1"\n'
    values,position,count=isd_parse(demo,'123',2022)
    assert position==('TEST',50.,-1.) and count==1
    assert np.allclose(values[datetime(2022,1,3,7,tzinfo=UTC)],(5,0,10,2))


def test_dap_probe_requires_clock_and_dimensions():
    data=b'pm25_rh35_gcc, [2][1][1][1]\n[0][0][0], 25.317993\n\n[1][0][0], 25.539352\n\ntime, [2]\n738157.0208333334, 738157.0625\nlev, [1]\n72.0\nlat, [1]\n51.0\nlon, [1]\n-1.5\n'
    result=geos_parse(data,35064,35065,564,714)
    assert list(result)==[datetime(2022,1,1,h,tzinfo=UTC) for h in (1,2)]
    with pytest.raises(ValueError,match='time coordinates'):
        geos_parse(data.replace(b'738157.0625',b'738157.1'),35064,35065,564,714)


def test_capture_uses_measured_receive_clock_and_preserves_revisions(tmp_path):
    start=datetime(2023,1,1,tzinfo=UTC); minute=timedelta(minutes=1)
    clock=iter(start+k*minute for k in range(4))
    db=tmp_path/'capture.db'
    a=capture(db,'fixture','monitor',lambda:(b'first',{'interval_end':start.isoformat()}),lambda:next(clock))
    b=capture(db,'fixture','monitor',lambda:(b'revised',{'interval_end':start.isoformat()}),lambda:next(clock))
    assert a['received_utc']==(start+minute).isoformat() and b['received_utc']==(start+3*minute).isoformat()
    assert a['sha256']!=b['sha256'] and verify(db)==2


def test_sparse_month_blocks_disclose_when_uncertainty_is_unidentifiable():
    a=dict(issue='2023-01-02T00:00:00+00:00',y=0,ref=1,estimate=.5)
    b=dict(issue='2023-02-02T00:00:00+00:00',y=0,ref=1,estimate=1.5)
    with pytest.raises(ValueError,match='no defensible resampling'):
        sparse_interval([a],'estimate','ref')
    r=sparse_interval([a,b],'estimate','ref')
    assert r['blocks']==2 and r['lower95']<r['skill']<r['upper95']
