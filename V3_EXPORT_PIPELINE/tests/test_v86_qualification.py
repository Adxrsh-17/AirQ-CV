from datetime import UTC,datetime

import numpy as np
import pytest

from V3_EXPORT_PIPELINE.v86_industrial import angle,qwind,standard_clock
from V3_EXPORT_PIPELINE.v86_operator import so2_reference_edges


def test_plant_clock_does_not_jump_in_summer():
    spec={'zone':'America/Chicago','offset_hours':-6}
    assert standard_clock('2024-07-08',23,spec)==datetime(2024,7,9,5,tzinfo=UTC)
    assert standard_clock('2024-02-05',0,spec)==datetime(2024,2,5,6,tzinfo=UTC)
    with pytest.raises(ValueError,match='fixed offset'):
        standard_clock('2024-07-08',23,dict(spec,offset_hours=-5))


def test_wind_boundary_and_calm_are_explicit():
    assert angle(350,10)==20
    assert qwind('010,1,N,0100,1')==(10.,10.)
    assert qwind('999,5,N,0030,5') is None
    assert qwind('120,1,N,0008,1') is None


def test_so2_tm5_interfaces_require_native_midpoint_agreement():
    a=np.array([np.arange(34),np.arange(1,35)]).T
    b=a/34
    native={'tm5_constant_a':{'constant':a,'units':'Pa'},'tm5_constant_b':{'constant':b,'units':'1'}}
    centers={k:dict(v,constant=np.asarray(v['constant']).mean(axis=1)[None,:]) for k,v in native.items()}
    x,y=so2_reference_edges(centers,native)
    np.testing.assert_array_equal(x,a)
    np.testing.assert_array_equal(y,b)
    centers['tm5_constant_a']['constant'][0,-1]+=1
    with pytest.raises(ValueError,match='layer definition'):
        so2_reference_edges(centers,native)
