from datetime import UTC, datetime, timedelta
from io import BytesIO

import numpy as np
import pytest

from V3_EXPORT_PIPELINE.v70_architecture import filter_step, split
from V3_EXPORT_PIPELINE.v70_events import onset_steps
from V3_EXPORT_PIPELINE.v70_india_probe import allowlisted_sensors, bounded_json
from V3_EXPORT_PIPELINE.v70_prospective import predictions
from V3_EXPORT_PIPELINE.v70_sources import CAL_END, FIT_END, monitor_url


def test_conditional_state_never_updates_on_missing_station():
    center=np.zeros(2); covariance=np.eye(2); A=.5*np.eye(2); Q=.1*np.eye(2); R=.1*np.ones(2)
    state,cov=filter_step(center,covariance,A,Q,R,np.array([2.,np.nan]))
    assert 0<state[0]<2 and state[1]==0 and cov[0,0]<cov[1,1]


def test_two_hour_onset_requires_below_then_above():
    assert onset_steps([0,12,20,0],10).tolist()==[True,False]
    assert onset_steps([20,12,0,11,0],10).tolist()==[False,False,False]


def test_onset_confirmatory_hour_purged_at_fit_boundary():
    h=timedelta(hours=1); rows=[dict(lead=1,issue=FIT_END-2*h,terminal=FIT_END-h),dict(lead=1,issue=CAL_END,terminal=CAL_END+h)]
    f,c,v=split(rows,1,extra=1)
    assert not f and not c and v==rows[-1:]


def test_monitor_route_refuses_exposed_or_protected_years():
    assert '2019' in monitor_url('CHBO',2019)
    for year in (2020,2023,2027):
        with pytest.raises(ValueError):monitor_url('CHBO',year)


def test_open_aq_sensor_binding_rejects_wrong_parameter_and_units():
    def row(i,name,unit):return {'id':i,'parameter':{'name':name,'units':unit}}
    doc={'results':[row(39335,'pm25','µg/m³'),row(12236274,'pm25','ppb'),row(55,'pm10','µg/m³'),row(44,'pm25','µg/m³')]}
    assert allowlisted_sensors(doc,{39335,12236274,55})=={39335}


def test_full_outage_does_not_manufacture_interval_predictions():
    i=datetime(2027,2,1,tzinfo=UTC)
    results=predictions({'sites':['A','B']},{'A':{},'B':{}},i)
    assert len(results)==4 and all(not r['present'] and r['bounds']=={} for r in results)


def test_unauthorized_response_expansion_leaves_remaining_data_unread(monkeypatch):
    class Reply:
        status_code=200
        headers={}

        def read(self, size, decode_content):
            assert decode_content is False
            return self.buffer.read(size)

        def __enter__(self):return self

        def __exit__(self,*_):pass

    reply=Reply(); reply.buffer=BytesIO(b'{"value":1}'); reply.raw=reply

    def send(url,**settings):
        assert url.endswith('/sensors/5/measurements')
        assert settings['allow_redirects'] is False
        assert settings['headers']['Accept-Encoding']=='identity'
        return reply

    monkeypatch.setattr('V3_EXPORT_PIPELINE.v70_india_probe.requests.get',send)
    with pytest.raises(ValueError,match='response body exceeded'):
        bounded_json('sensors/5/measurements',{},'synthetic',4)
    assert reply.buffer.tell()==4
