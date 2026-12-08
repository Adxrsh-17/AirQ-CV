from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from airq_s2_earthsearch.pipeline import (
    BANDS, OUTPUT_NAMES, Grid, composite, filter_items, norm_index,
    write_outputs, utc_date,
)


def stac_item(tmp_path: Path, *, date: str = "2024-01-03T03:00:00Z", label: str = "s01") -> dict:
    """9 one-band reflectance COGs + one SCL, 120m x120m, all local."""
    tr = from_origin(500000, 1000120, 20, 20)
    assets = {}
    dn_by_key = {"blue": 2000, "green": 2000, "red": 3000,
                 "rededge1": 4000, "rededge2": 4500, "rededge3": 4800,
                 "nir": 7000, "swir16": 5000, "swir22": 4500}
    for _, asset_key in BANDS:
        raster = tmp_path / (label + "_" + asset_key + ".tif")
        a = np.full((6, 6), dn_by_key[asset_key], dtype=np.uint16)
        # A cloudy pixel contains high reflectance; it must not pollute the mean.
        a[0, 0] = 10000
        with rasterio.open(raster, "w", driver="GTiff", width=6, height=6,
                           count=1, dtype="uint16", crs="EPSG:32644", transform=tr,
                           nodata=0) as f:
            f.write(a, 1)
        assets[asset_key] = {"href": str(raster),
                             "raster:bands": [{"scale": 0.0001, "offset": -0.1}]}
    pcl = tmp_path / (label + "_scl.tif")
    mask = np.full((6, 6), 4, dtype=np.uint8)
    mask[0, 0] = 9
    with rasterio.open(pcl, "w", driver="GTiff", width=6, height=6,
                       count=1, dtype="uint8", crs="EPSG:32644", transform=tr,
                       nodata=0) as f:
        f.write(mask, 1)
    assets["scl"] = {"href": str(pcl)}
    return {"type": "Feature", "id": label, "collection": "sentinel-2-l2a",
            "properties": {"datetime": date, "eo:cloud_cover": 2.8},
            "assets": assets}


def test_one_cell_cloud_mask_and_radiometric_offset(tmp_path):
    scene = stac_item(tmp_path)
    grid = Grid("EPSG:32644", from_origin(500000, 1000120, 120, 120), 1, 1)
    got = composite(grid, [scene], analysis_resolution_m=20, tile_pixels=1)
    vals = got["values"][:, 0, 0]
    np.testing.assert_allclose(vals[:9], [.1, .1, .2, .3, .35, .38, .6, .4, .35], rtol=1e-5)
    assert np.isclose(vals[9], 0.5)  # (B8-B4)/(B8+B4)
    assert np.isclose(vals[10], -0.2)  # (B11-B8)/(B11+B8)
    assert np.isclose(vals[11], 0.2)  # (B8-B11)/(B8+B11)
    assert np.all(got["valid_samples"][:, 0, 0] == 35)
    assert got["scene_count"][0, 0] == 1
    assert got["covered_samples"][0, 0] == 36
    assert got["clear_samples"][0, 0] == 35
    assert np.isclose(got["clear_fraction"][0, 0], 35/36)


def test_two_scenes_accumulate_and_no_future_data(tmp_path):
    first = stac_item(tmp_path, label="first", date="2024-01-02T12:00:00Z")
    last = stac_item(tmp_path, label="last", date="2024-01-07T12:00:00Z")
    got = filter_items([last, first], utc_date("2024-01-01"), utc_date("2024-01-06"),
                       utc_date("2024-01-06"))
    assert [x["id"] for x in got] == ["first"]
    both = filter_items([first, last], utc_date("2024-01-01"), utc_date("2024-01-10"),
                        utc_date("2024-01-09"), latency_days=3)
    assert [x["id"] for x in both] == ["first"]
    grid = Grid("EPSG:32644", from_origin(500000, 1000120, 120, 120), 1, 1)
    multi = composite(grid, [first, last], analysis_resolution_m=20, tile_pixels=1)
    assert np.all(multi["valid_samples"][:, 0, 0] == 70)
    assert multi["scene_count"][0, 0] == 2


def test_missing_source_data_preserves_nan(tmp_path):
    grid = Grid("EPSG:32644", from_origin(500000, 1000120, 120, 120), 1, 1)
    result = composite(grid, [], analysis_resolution_m=20, tile_pixels=1)
    assert np.isnan(result["values"]).all()
    assert (result["valid_samples"] == 0).all()
    assert np.isnan(result["clear_fraction"]).all()


def test_outputs_and_checksums(tmp_path):
    scene = stac_item(tmp_path)
    grid = Grid("EPSG:32644", from_origin(500000, 1000120, 120, 120), 1, 1)
    result = composite(grid, [scene], analysis_resolution_m=20, tile_pixels=1)
    out = tmp_path / "export"
    settings = {"scl_clear": [4, 5, 6], "analysis_resolution_m": 20,
                "start_inclusive": "2024-01-01", "end_exclusive": "2024-01-06"}
    doc = write_outputs(out, grid, result, [scene], settings)
    assert doc["summary"]["spectrally_covered_target_pixels"] == 1
    assert doc["grid"]["crs"] == "EPSG:32644"
    with rasterio.open(out / "s2_values.tif") as ds:
        assert tuple(ds.descriptions) == OUTPUT_NAMES
        assert np.isclose(ds.read(10)[0, 0], 0.5)
    hashes = json.loads((out / "checksums.sha256.json").read_text())
    for name, digest in hashes.items():
        assert hashlib.sha256((out/name).read_bytes()).hexdigest() == digest
    with pytest.raises(FileExistsError):
        write_outputs(out, grid, result, [scene], settings)


def test_near_zero_denominator_is_missing():
    ratio = norm_index(np.array([0.0, 0.7], np.float32),
                       np.array([0.0, 0.2], np.float32))
    assert np.isnan(ratio[0])
    assert np.isfinite(ratio[1])


def test_bad_time_rejected():
    with pytest.raises(ValueError):
        filter_items([], utc_date("2024-01-06"), utc_date("2024-01-01"),
                     utc_date("2024-01-06"))


def test_offline_validation(tmp_path):
    from airq_s2_earthsearch.validate import validate_export
    scene = stac_item(tmp_path)
    grid = Grid("EPSG:32644", from_origin(500000, 1000120, 120, 120), 1, 1)
    result = composite(grid, [scene], analysis_resolution_m=20, tile_pixels=1)
    out = tmp_path / "validated"
    write_outputs(out, grid, result, [scene], {"scl_clear": [4,5,6]})
    assert validate_export(out)["ok"]
    with (out / "s2_manifest.json").open("a") as f:
        f.write(" ")
    report = validate_export(out)
    assert not report["ok"]
    assert "Checksum mismatch: s2_manifest.json" in report["errors"]
