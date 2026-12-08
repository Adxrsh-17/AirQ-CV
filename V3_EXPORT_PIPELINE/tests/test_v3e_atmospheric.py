import numpy as np
import pytest

from V3_EXPORT_PIPELINE.v3e_source import crop, fields_url
from V3_EXPORT_PIPELINE.v3e_atmospheric import features, fitted_parameters, paired_bands
from V3_EXPORT_PIPELINE.contract import utc


def test_three_exact_leads_and_pressure_selector():
    cycle = utc("2022-08-22T12:00:00Z")
    low, middle, high = (fields_url(cycle,t) for t in (12,72,132))
    assert all("time=all" in url for url in (low,middle,high))
    assert "vertCoord=85000" in middle
    assert "vertCoord" not in low and "vertCoord" not in high


def test_crop_matches_geographic_centers_with_ascending_latitude():
    lat = np.array([8.0,8.25])
    lon = np.array([77.0,77.25])
    maps = np.array([[[1,2],[3,4]]])
    grid = dict(crs="EPSG:4326",transform=[.25,0,76.875,0,-.25,8.375],width=2,height=2)
    assert np.array_equal(crop(lat,lon,maps,grid),maps[:,::-1])
    with pytest.raises(ValueError):
        crop(lat+.1,lon,maps,grid)


def test_physical_features_difference_cumulative_precipitation_and_mask_terrain():
    first = np.array([[2.,4.]])
    center = np.array([[[5.,8.]],[[1000.,300.]],[[3.,6.]],[[4.,8.]],[[99000.,80000.]]])
    last = np.array([[7.,11.]])
    values, receipt = features(first,center,last,np.array([[[3.,0.]],[[4.,1.]]]))
    assert np.allclose(np.expm1(values[[0,3,4],0,0]),[5,3,2])
    assert np.isnan(values[1:3,0,1]).all()
    assert receipt["underground_cells"]==1
    with pytest.raises(ValueError,match="Cumulative precipitation"):
        features(first,center,first,np.ones((2,1,2)))


def test_constrained_ridge_respects_rain_sign_without_restricting_wind():
    x = np.array([[-1,1],[-1,-1],[1,1],[1,-1]],dtype=float)
    features = np.zeros((len(x),5))
    features[:,[1,3]] = x
    _,_,coef = fitted_parameters(features,x[:,0]*2+x[:,1],[1,3],.25,True)
    assert coef[0]>1 and coef[1]<=0 and abs(coef[1])<1e-5


def test_simultaneous_paired_bands_use_full_aligned_blocks():
    baseline = np.arange(1.,37.)
    cfg = {"bootstrap_minimum_nominal_blocks":4,"bootstrap_seed":2023,"bootstrap_draws":399}
    result = paired_bands([(baseline*.9,baseline),(np.ones_like(baseline)*9,baseline)],np.arange(36),cfg)
    assert np.allclose(result[0],[.1,.1,.1,.1])
    assert result[1][3]-result[1][2] >= result[1][1]-result[1][0]
    with pytest.raises(ValueError,match="temporal-block"):
        paired_bands([(baseline,baseline)],np.arange(36)*2,cfg)
