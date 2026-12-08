from datetime import UTC, datetime, timedelta
import json

import numpy as np
import pytest

from V3_EXPORT_PIPELINE.v68_capture import capture
from V3_EXPORT_PIPELINE.v69_live import as_of, eligible_rows, forecast_delivery_ok
from V3_EXPORT_PIPELINE.v69_network import peer_features
from V3_EXPORT_PIPELINE.v69_sources import rural_hours
from V3_EXPORT_PIPELINE.v69_transport import transport_peer


def test_expanded_peers_do_not_include_any_future_values():
    local=(5.,5.,5.,5.,0.,0.,0.)
    close=(6.,5.,4.,4.,2.,0.,0.); far=(16.,5.,4.,4.,12.,0.,0.)
    regional,nearest,weighted=peer_features(local,[(60.,far),(20.,close)],10.)
    assert regional==(6.,2.,7.,7.,.5) and nearest==(1.,1.,2.)
    assert weighted[0]==pytest.approx(3.5)


def test_noncausal_source_hour_rejected_and_direction_reversed():
    i=datetime(2021,1,1,tzinfo=UTC); h=timedelta(hours=1)
    r=dict(site='a',terminal=i+3*h,cutoff=i-h)
    g={'a':dict(lat=0.,lon=0.),'b':dict(lat=0.,lon=-1.)}
    values={'b':{i-5*h:9.,i:700.}}
    assert transport_peer(r,np.array([4.,0.]),values,g,'directed')==(9.,1,4.)
    assert transport_peer(r,np.array([4.,0.]),values,g,'reverse')[0] is None
    assert transport_peer(r,np.array([12.,0.]),values,g,'same_age')[0] is None


def test_rural_explicit_hour_ending_and_provisional_mask():
    title='Data supplied by UK-AIR\nAll Data GMT hour ending\nRows begining ## are Provisional\nChilbolton Observatory PM<sub>2.5</sub> particulate matter (Hourly measured) ug/m-3\n'
    header=','.join(['Date',*[f'{j:02d}:00' for j in range(1,25)]])+'\n'
    content=title+header+'01-01-2020'+',4'*24+'\n##02-01-2020'+',8'*24+'\n'
    data,_=rural_hours(content.encode(),2020)
    assert len(data)==24 and data[datetime(2020,1,2,tzinfo=UTC)]==4


def test_provisional_flag_is_a_dated_revision_mask(tmp_path):
    stop=datetime(2026,11,20,7,tzinfo=UTC); start=stop-timedelta(hours=1); received=stop+timedelta(minutes=30)
    sample=dict(period=dict(datetimeFrom={'utc':start.isoformat()},datetimeTo={'utc':stop.isoformat()}),value=15.,
                parameter=dict(name='pm25',units='µg/m³'),flagInfo=dict(hasFlags=False))
    def save(updated,t):
        rows=eligible_rows({'results':[updated]},start,stop)
        encoded=json.dumps(dict(site='site_5361',sensor=12,rows=rows)).encode()
        return capture(tmp_path/'snapshot.db','openaq_site_5361',lambda:(encoded,200),dict(measured_at=t,offset_seconds=0.),lambda:t)
    save(sample,received)
    late=received+timedelta(minutes=20)
    save(dict(sample,flagInfo={'hasFlags':True}),late)
    assert as_of(tmp_path/'snapshot.db',received,[('site_5361',stop)])[0]['present']
    assert not as_of(tmp_path/'snapshot.db',late,[('site_5361',stop)])[0]['present']


def test_forecast_receipt_requires_actual_delivery_and_lead_coverage():
    i=datetime(2027,1,1,0,tzinfo=UTC); h=timedelta(hours=1)
    proof=dict(type='acquisition',result='ok',received=(i-h).isoformat())
    assert forecast_delivery_ok(proof,i,i-6*h,[i,i+6*h],[i+6*h])
    assert not forecast_delivery_ok(proof,i,i-6*h,[i],[i+6*h])
    assert not forecast_delivery_ok(dict(proof,received=(i+h).isoformat()),i,i-6*h,[i+6*h],[i+6*h])
