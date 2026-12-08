from datetime import datetime, timezone

import numpy as np
import pytest
from rasterio import Affine
from shapely.geometry import box

from airq_s2_earthsearch.assets import select_items
from airq_s2_earthsearch.native import Geometry, Raster, compose, optical_scene, pixel_weights
from airq_s2_earthsearch.pipeline import Grid
from airq_s2_earthsearch.radiometry import UnresolvedRadiometry, calibration, paired_encoding


@pytest.mark.parametrize("baseline,flag,offset,expected", [
    ("02.14", False, 0, 0), ("04.00", False, -0.1, -0.1), ("04.00", True, 0, 0),
])
def test_radiometry_decodes_each_supported_state(baseline, flag, offset, expected):
    props = {"s2:processing_baseline": baseline, "earthsearch:boa_offset_applied": flag}
    asset = {"raster:bands": [{"nodata": 0, "scale": 0.0001, "offset": offset}]}
    rule = calibration(props, "B2", asset)
    values, valid = rule.decode(np.array([0, 800, 1000, 65535]), np.ones(4, bool))
    np.testing.assert_array_equal(valid, [False, True, True, False])
    np.testing.assert_allclose(values[valid], np.array([0.08, 0.1]) + expected, atol=1e-7)
    if expected == -0.1:
        assert values[2] == 0.0 and values[1] < 0


@pytest.mark.parametrize("band_meta,flag", [({"offset": -0.1}, True), ({}, False), ({"offset": 0}, None)])
def test_unresolved_metadata_fails_closed(band_meta, flag):
    props = {"s2:processing_baseline": "04.00", "earthsearch:boa_offset_applied": flag}
    with pytest.raises(UnresolvedRadiometry):
        calibration(props, "B2", {"raster:bands": [dict(nodata=0, scale=0.0001, **band_meta)]})


def test_paired_and_original_radiometry():
    dn = np.arange(2000, 2064).astype(np.uint16)
    valid = np.ones_like(dn, bool)
    assert paired_encoding(dn, dn, valid, -1000) == "unchanged"
    assert paired_encoding(dn - 1000, dn, valid, -1000) == "offset_applied"
    with pytest.raises(UnresolvedRadiometry):
        paired_encoding(dn - 999, dn, valid, -1000)
    asset = {"raster:bands": [{"nodata": 0, "scale": 0.0001, "offset": -0.1}]}
    exact = (10000, {"B2": -1000}, {"NODATA": 0, "SATURATED": 65535})
    assert calibration({"s2:processing_baseline": "04.00"}, "B2", asset, exact).offset == -0.1


def test_partial_pixels_have_exact_planar_fraction():
    _, _, w = pixel_weights(box(2, 1, 8, 9), Affine(5,0,0,0,-5,10), (2,2))
    np.testing.assert_allclose(w, [[.25,.25],[.25,.25]])
    _, _, w = pixel_weights(box(-5, 1, 5, 9), Affine(5,0,0,0,-5,10), (2,2))
    np.testing.assert_allclose(w.sum(), .5)


def test_mixed_native_resolution_clouds_and_post_mean_index():
    grid = Grid("EPSG:32644", Affine(40,0,0,0,-40,40), 1, 1)
    geometry = Geometry(grid, np.ones((1,1), bool))
    scl = Raster(np.array([[4, 9], [6, 0]]), np.ones((2,2), bool), Affine(20,0,0,0,-20,40), grid.crs)
    def read(name):
        if name in ("B11", "B12"):
            d = np.full((2,2), .2, np.float32)
            return Raster(d, np.ones_like(d, bool), scl.transform, scl.crs)
        d = np.full((4,4), .1, np.float32)
        if name == "B8":
            d[:2,:2] = .7
        return Raster(d, np.ones_like(d, bool), Affine(10,0,0,0,-10,40), scl.crs)
    data, coverage, clear, observed = optical_scene(geometry,scl,read,.1)
    np.testing.assert_allclose(data[6], .6, atol=1e-6)
    np.testing.assert_allclose(clear, .5)
    np.testing.assert_allclose(observed, .75)
    payload, cov = compose([data,data], [coverage,coverage], geometry.domain, candidates=2)
    assert (payload["contributor_count"] == 2).all()
    np.testing.assert_allclose(cov, .5)


def test_temporal_dedup_uses_earliest_eligible_generation():
    def item(ver):
        return dict(id=str(ver), properties={"datetime":"2020-01-01T00:00:00Z",
                    "s2:generation_time":f"2020-01-{ver:02}T00:00:00Z", "s2:processing_baseline":"04.00",
                    "s2:product_uri":f"S2A_MSIL2A_20200101T000000_N0400_R119_T44PLV_202001{ver:02}T000000.SAFE"})
    def t(day):
        return datetime(2020,1,day,tzinfo=timezone.utc)
    selected, excluded = select_items([item(3),item(2),item(7)], t(1),t(5),t(6))
    assert [x["id"] for x in selected] == ["2"]
    assert {r for _,r in excluded} == {"post_issue_generation", "superseded_by_earlier_generated_version"}


