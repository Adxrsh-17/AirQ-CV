import numpy as np
import pytest

from V3_EXPORT_PIPELINE.v85_operator import dataclock,overlap_profile,tm5_layers


def test_overlap_keeps_partial_column_and_reports_unknown_air():
    bounds=[0,400,1000]
    q, gap=overlap_profile([2,3],bounds,[0,500,1100])
    np.testing.assert_allclose(q,[2.5,2.5])
    np.testing.assert_allclose(gap,[0,100])


def test_tm5_surface_order_and_tropopause_included():
    e,order,mask=tm5_layers([[0,0],[0,0]],[[1,.6],[.6,0]],1000,0)
    np.testing.assert_allclose(e,[0,600,1000])
    np.testing.assert_array_equal(order,[1,0])
    np.testing.assert_array_equal(mask,[False,True])


def test_native_delta_matches_reference_date_before_applying_offset():
    clock={'metadata':{'time':{'units':'seconds since 2010-01-01 00:00:00','constant':[430358400]},
                       'delta_time':{'units':'milliseconds since 2023-08-22 00:00:00Z'}}}
    assert dataclock(clock,{'delta_time':30043960}).isoformat()=='2023-08-22T08:20:43.960000+00:00'
    clock['metadata']['time']['constant']=[0]
    with pytest.raises(ValueError,match='reference'):
        dataclock(clock,{'delta_time':0})
