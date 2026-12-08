from datetime import UTC, datetime, timedelta

import pytest

from V3_EXPORT_PIPELINE.v68_benchmark import episode_starts, finite_quantile
from V3_EXPORT_PIPELINE.v68_capture import capture, seal_forecast, verify
from V3_EXPORT_PIPELINE.v68_transport import peer_signal


def test_episode_breaks_at_missing_hour():
    start=datetime(2021,1,5,tzinfo=UTC); h=timedelta(hours=1)
    data={start:2,start+h:20,start+2*h:25,start+4*h:20,start+5*h:21}
    assert episode_starts(data,10,start,start+7*h)==[start+h]


def test_calibration_uses_finite_sample_order():
    assert finite_quantile(range(9),.9)==8


def test_transport_requires_available_upwind_history():
    t=datetime(2021,1,1,tzinfo=UTC); h=timedelta(hours=1)
    sites={'a':dict(lon=0.,lat=0.),'b':dict(lon=-1.,lat=0.)}
    row=dict(site='a',terminal=t+3*h,cutoff=t-h)
    data={'b':{t-5*h:9.,t:200.}}
    # 111 km / 14.4 km/h gives ~7.7 hours of travel.
    import numpy as np
    assert peer_signal(row,data,sites,np.array([4.,0.]),45)==9.
    assert peer_signal(row,data,sites,np.array([-4.,0.]),45) is None
    assert peer_signal(row,data,sites,np.array([12.,0.]),45) is None


def test_capture_logs_failure_and_preserves_revision_and_forecast(tmp_path):
    db=tmp_path/'test.db'; t=datetime(2021,1,1,tzinfo=UTC); check=dict(measured_at=t,offset_seconds=.1)
    def fail(): raise TimeoutError('credential must be absent from the receipt')
    receipt=capture(db,'feed_a',fail,check,lambda:t)
    assert receipt['result']=='timeout' and receipt['sha256'] is None
    usable=capture(db,'feed_a',lambda:(b'fixture',200),check,lambda:t)
    revision=capture(db,'feed_a',lambda:(b'changed',200),check,lambda:t)
    assert revision['sha256']!=usable['sha256']
    with pytest.raises(ValueError,match='unavailable'):
        seal_forecast(db,t,t,check,[receipt['seal']],'a'*64,b'forecast')
    forecast=seal_forecast(db,t,t,check,[usable['seal']],'a'*64,b'forecast')
    assert verify(db,forecast['seal'])['receipts']==4
    with pytest.raises(ValueError,match='already sealed'):
        seal_forecast(db,t,t,check,[revision['seal']],'a'*64,b'other')
    late=capture(db,'feed_a',lambda:(b'late',200),check,lambda:t+timedelta(minutes=3))
    with pytest.raises(ValueError,match='unavailable'):
        seal_forecast(db,t+timedelta(minutes=1),t+timedelta(minutes=1),check,[late['seal']],'a'*64,b'forecast')
    with pytest.raises(ValueError,match='Clock verification'):
        capture(db,'feed_a',lambda:(b'changed',200),check,lambda:t+timedelta(hours=1))
