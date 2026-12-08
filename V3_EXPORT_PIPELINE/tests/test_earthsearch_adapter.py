import json

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine

from V3_EXPORT_PIPELINE import earthsearch_adapter as adapter
from V3_EXPORT_PIPELINE.verify import digest


def save_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def source_tile(tmp_path):
    run, tile = tmp_path / "run", tmp_path / "tile"
    (run / "source_snapshot").mkdir(parents=True)
    tile.mkdir()
    parent = dict(crs="EPSG:6933", width=3, height=3, transform=[5000, 0, 0, 0, -5000, 20000])
    grid = dict(parent, width=2, height=1, transform=[5000, 0, 5000, 0, -5000, 15000])
    bitmap = np.ones((3, 3), bool)
    bitmap[1, 2] = False
    np.save(run / "domain.npy", bitmap)
    config = run / "source_snapshot/pilot.json"
    save_json(config, {"s2": {"latency_assumption_days": 20, "scl_classes": [4, 5, 6]}})
    row = dict(kind="s2", start="2020-12-01T00:00:00Z", end="2020-12-31T00:00:00Z", issue="2021-01-20T00:00:00Z")
    save_json(run / "plan.json", dict(version="synthetic", planned=[row], final_access=False, grid=parent,
                                     config_sha256=digest(config), domain_sha256=digest(run / "domain.npy")))
    leaves = {k: f"s2_{k}.tif" for k in adapter.SUPPORT_FILES}
    props = {"datetime": "2020-12-01T07:01:00Z", "s2:generation_time": "2020-12-03T08:00:00Z",
             "s2:product_uri": "S2A_MSIL2A_20201201T070100_N0214_R119_T44PLV_20201203T080000.SAFE"}
    collection = "sentinel-2-l2a"
    assets = {key: {"href": f"https://example.test/{key}.tif", "raster:bands": [{"scale": 0.0001}]}
              for key in adapter.SOURCE_KEYS}
    stac = dict(id="item", collection=collection, properties=props, assets=assets)
    items_file = tmp_path / "items.json"
    save_json(items_file, {"features": [stac]})
    settings = dict(start_inclusive=row["start"], end_exclusive=row["end"], issue_time=row["issue"],
                    latency_days=20, truncated_scene_set=False, processed_scene_count=1, query_scene_count=1,
                    scl_clear=[4, 5, 6], analysis_resolution_m=60, cloud_max_percent=100)
    manifest = dict(status="EXPLORATORY_S2_PILOT_OUTPUT", collection=collection, grid=grid, settings=settings,
                    outputs=leaves, source_items=[dict(id="item", datetime=props["datetime"], assets=assets)],
                    band_names=list(adapter.EARTHSEARCH_FIELDS), aggregation="sampling")
    save_json(tile / "s2_manifest.json", manifest)
    outputs = {
        "values": np.full((12, 1, 2), 0.23, np.float32), "valid_samples": np.full((12, 1, 2), 8, np.uint32),
        "scene_count": np.ones((1, 1, 2), np.uint16), "clear_fraction": np.ones((1, 1, 2), np.float32),
        "clear_samples": np.full((1, 1, 2), 8, np.uint32), "covered_samples": np.full((1, 1, 2), 8, np.uint32),
    }
    for key, val in outputs.items():
        with rasterio.open(tile / leaves[key], "w", driver="GTiff", dtype=val.dtype, count=val.shape[0],
                           width=grid["width"], height=grid["height"], crs=grid["crs"],
                           transform=Affine(*grid["transform"])) as f:
            f.write(val)
            if val.shape[0] == 12:
                f.descriptions = adapter.EARTHSEARCH_FIELDS
    checksums = tile / "checksums.sha256.json"
    save_json(checksums, {f: digest(tile / f) for f in [*leaves.values(), "s2_manifest.json"]})
    replay = tmp_path / "field_counts.npz"
    np.savez(replay, contributor_count=np.ones((12, 1, 2), np.uint16),
             fields=np.array(adapter.EARTHSEARCH_FIELDS), source_checksum_manifest=digest(checksums))
    return run, tile, items_file, replay


def test_import_preserves_scene_counts_and_applies_sealed_domain(source_tile, tmp_path):
    out = tmp_path / "adapted"
    result = adapter.adapt(*source_tile, out)
    assert result["fields"] == list(adapter.CORE_FIELDS)
    assert not result["statewide_complete"] and not result["operational_use"]
    assert (result["row_offset"], result["col_offset"]) == (1, 1)
    with np.load(out / "arrays.npz", allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["contributor_count"][:, 0, 0], 1)
        np.testing.assert_array_equal(arrays["contributor_count"][:, 0, 1], 0)
        assert np.isnan(arrays["values"][:, 0, 1]).all()
    with np.load(out / "sample_support.npz", allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["sample_count"][:, 0, 0], 8)


def test_import_rejects_post_issue_generation(source_tile, tmp_path):
    items = adapter.read_json(source_tile[2])
    items["features"][0]["properties"]["s2:generation_time"] = "2021-01-21T00:00:00Z"
    save_json(source_tile[2], items)
    out = tmp_path / "adapted"
    with pytest.raises(ValueError, match="generation"):
        adapter.adapt(*source_tile, out)
    assert not out.exists()


def test_import_rejects_corrupt_raster(source_tile, tmp_path):
    with (source_tile[1] / "s2_values.tif").open("ab") as f:
        f.write(b"invalid")
    with pytest.raises(ValueError, match="checksum"):
        adapter.adapt(*source_tile, tmp_path / "adapted")


def test_grid_rejects_half_cell_offset():
    ref = dict(crs="EPSG:6933", height=2, width=2, transform=[5000, 0, 0, 0, -5000, 10000])
    shifted = dict(ref, height=1, width=1, transform=[5000, 0, 2500, 0, -5000, 7500])
    with pytest.raises(ValueError, match="subwindow"):
        adapter.cell_window(shifted, ref)
