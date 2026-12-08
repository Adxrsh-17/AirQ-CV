from datetime import UTC,datetime

import numpy as np
import pytest

from V3_EXPORT_PIPELINE.v88_operator import model_at,native_scan_time


def test_origin_bracketing_conserves_pressure_and_keeps_all_levels():
    origin=datetime(2023,1,28,12,tzinfo=UTC)
    interfaces=np.concatenate([np.zeros(138),np.linspace(0,1,138)])
    model={(origin,lead,'sp',0):np.array([p]) for lead,p in ((18,99000),(21,101000))}
    model.update({(origin,h,'NO2',i):np.array([1e-9]) for h in (18,21) for i in range(1,138)})
    coeff={(origin,h):interfaces.copy() for h in (18,21)}
    pressure,moles=model_at(model,coeff,origin,'NO2',18,21,.5)
    assert pressure.shape==(138,1) and moles.shape==(137,1)
    assert pressure[-1,0]==100000.0 and moles.sum()>0
    coeff[origin,21][0]=5
    with pytest.raises(ValueError,match='half-level'):
        model_at(model,coeff,origin,'NO2',18,21,.5)


def test_select_native_per_pixel_millisecond_offset():
    scene=dict(native_axes=[1,1,2],metadata={'time':dict(units='seconds since 2023-01-01',constant=[0]),
               'delta_time':dict(units='milliseconds since 2023-01-01',shape=[1,1,2])})
    assert native_scan_time(scene,dict(delta_time=[1000,2000],ground_pixel=1)).second==2
    with pytest.raises(ValueError,match='timing axis'):
        native_scan_time(scene,dict(delta_time=[1000],ground_pixel=0))
