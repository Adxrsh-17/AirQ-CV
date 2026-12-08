from datetime import datetime
import json

import numpy as np
import pytest

from V3_EXPORT_PIPELINE.v88_ads import inputs
from V3_EXPORT_PIPELINE.v88_scope import eligible_scenes
from V3_EXPORT_PIPELINE import v88_native


def test_candidate_scene_ranking_uses_geometry_only():
    a=dict(gas='NO2',date='2023-02-01',roi_center_contained='True',coverage_fraction='.92',orbit='27040',name='original')
    b=dict(a,coverage_fraction='.99',orbit='27041',name='better')
    c=dict(b,roi_center_contained='False',orbit='27042')
    assert eligible_scenes([c,a,b])[('NO2','2023-02-01')]==b


def test_ads_request_stays_on_original_forecast_times_and_levels():
    dates=[datetime(2023,month,1,12).isoformat()+'+00:00' for month in range(1,7)]
    scope={'ads_cycles':dates,'steps':[18,21],'area':[13.8,79.6,12.6,80.8]}
    spec=inputs(scope,'profile')['inputs']
    assert len(spec['date'])==6 and spec['leadtime_hour']==['18','21'] and len(spec['model_level'])==137
    assert spec['type']==['forecast']
    with pytest.raises(ValueError):
        inputs(dict(scope,ads_cycles=dates[:5]+['2024-01-01T12:00:00+00:00']),'surface')


def test_native_coordinates_are_serializable(monkeypatch):
    monkeypatch.setattr(v88_native,'locate',lambda *fields: (
        (slice(np.int64(10),12),slice(np.int64(20),22)),[(1,1,np.float32(13),np.float32(80))]))
    native=np.zeros((1,30,30))
    record=v88_native.read_first_fields({'PRODUCT':{'latitude':native,'longitude':native}},[13,80],1)
    assert json.loads(json.dumps(record))['pixels'][0]['ground_pixel']==21
