from copy import deepcopy
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from V3_EXPORT_PIPELINE.contract import (HERE, NO_CATALOG_ASSET, UNATTRIBUTED_GAP, UTC,
                                        load_boundary, read_json, target_grid, utc,
                                        validate_config, validate_remote_records)
from V3_EXPORT_PIPELINE.covariates import by_availability, grid_tiles, windows
from V3_EXPORT_PIPELINE.pilot import attempt_path, prepare, rows
from V3_EXPORT_PIPELINE.remote import NODATA, decode
from V3_EXPORT_PIPELINE.verify import verify


@pytest.fixture
def config():
    return read_json(HERE/"pilot.json")


def test_statewide_grid_is_reproducible(config):
    grid,domain=target_grid(config,load_boundary())
    assert grid.crs=="EPSG:6933"
    assert grid.affine.a==5000 and grid.affine.e==-5000
    assert domain.shape==grid.shape and 0<domain.sum()<domain.size
    assert grid.bounds[0]<grid.bounds[2] and grid.bounds[1]<grid.bounds[3]
    assert grid.ee_grid()["dimensions"]==dict(width=grid.width,height=grid.height)


def test_optical_tiles_are_an_exact_partition(config):
    grid, _ = target_grid(config, load_boundary())
    visits = np.zeros(grid.shape, dtype=int)
    for row, col, tile in grid_tiles(grid, 24):
        assert tile.affine @ (0, 0) == grid.affine @ (col.start, row.start)
        assert tile.shape == (row.stop - row.start, col.stop - col.start)
        visits[row, col] += 1
    np.testing.assert_array_equal(visits, 1)


def test_schedule_is_bounded_before_data_reads(config):
    assert len(validate_config(config))==8
    invalid=deepcopy(config)
    invalid["pilot_starts_utc"][-1]="2024-12-25"
    with pytest.raises(ValueError,match="protected"):
        validate_config(invalid)
    invalid=deepcopy(config)
    invalid["s5p"]["CO"]["collection"]="COPERNICUS/S5P/NRTI/L3_CO"
    with pytest.raises(ValueError,match="Unreviewed gas"):
        validate_config(invalid)
    with pytest.raises(ValueError):
        attempt_path("../V1")


def record(index, orbit, stamp, start, end):
    return dict(properties={"system:index":index,"system:time_start":stamp.timestamp()*1000,
                            "ORBIT":orbit,
                            "PRODUCT_ID":f"S5P_OFFL_L2__SO2____{start}_{end}_12345_01_020401_20200112T120000"})


def test_offl_lineage_uses_eligible_whole_orbit_and_deduplicates():
    collection="COPERNICUS/S5P/OFFL/L3_SO2"
    lo,hi=utc("2020-01-01T00:00:00Z"),utc("2020-01-06T00:00:00Z")
    out=record("straddle",1,lo,"20191231T233000","20200101T011100")
    accepted=record("valid",2,lo+timedelta(days=1),"20200102T003100","20200102T021200")
    args=dict(limit=32,key=lambda p:p["ORBIT"],time_rule="whole_orbit")
    rows=validate_remote_records([out,accepted],collection,lo,hi,**args)
    assert [r["asset_id"] for r in rows]==[f"{collection}/valid"]
    assert rows[0]["sensing_end_utc"]=="2020-01-02T02:12:00Z"
    with pytest.raises(ValueError,match="duplicate"):
        validate_remote_records([out,accepted,accepted],collection,lo,hi,**args)
    future=record("future",3,hi,"20200106T000000","20200106T001000")
    with pytest.raises(ValueError,match="escaped"):
        validate_remote_records([future],collection,lo,hi,**args)


def test_mask_codec_preserves_zero_negative_and_unattributed_gap():
    raw=np.array([[[-0.005,0,NODATA,2]], [[2,1,0,1]], [[1,1,0,1]]],np.float32)
    domain=np.array([[True,True,True,False]])
    data=decode(raw,["column"],domain,eligible=2,candidate_count=2)
    np.testing.assert_array_equal(data["values"][0,0,:2],raw[0,0,:2])
    assert np.isnan(data["values"][0,0,2:]).all()
    np.testing.assert_array_equal(data["valid"].ravel(),[True,True,False,False])
    np.testing.assert_array_equal(data["contributor_count"].ravel(),[2,1,0,0])
    assert data["status"][0,0,2]==UNATTRIBUTED_GAP
    empty=np.array([[[NODATA]],[[0]],[[0]]],np.float32)
    assert decode(empty,["column"],np.ones((1,1),bool),0,0)["status"].item()==NO_CATALOG_ASSET
    modified=raw.copy()
    modified[1,0,1]=0
    with pytest.raises(AssertionError):
        decode(modified,["column"],domain,2,2)
    modified=raw.copy()
    modified[0,0,2]=0
    with pytest.raises(AssertionError):
        decode(modified,["column"],domain,2,2)


def test_covariate_intervals_and_generation_cutoff(config):
    issue=utc("2021-01-20T00:00:00Z")
    optical,weather=windows(issue,config)
    assert issue-optical[1]==timedelta(days=20)
    assert issue-weather[1]==timedelta(days=120)
    good,bad=[dict(timestamp_utc=optical[0].isoformat(),
                   properties={"GENERATION_TIME":(issue+timedelta(hours=i)).timestamp()*1000})
              for i in (-1,1)]
    assert by_availability([good,bad],issue)==([good],[bad])


def test_offline_manifest_and_gate_cannot_pass_without_payload(tmp_path):
    run=tmp_path/"isolated"
    prepare(run)
    report=verify(run)
    assert report["n_expected"]==28 and report["n_measured"]==0
    assert report["l3_transport_checks"]=="NOT_RUN"
    assert report["full_scientific_gate"]=="BLOCKED_UPSTREAM_QA_ATTRIBUTION"
    assert not report["full_export_authorized"] and not report["final_access"]
    assert (run/"V3_DATASET_MANIFEST.csv").read_text().count("NOT_RUN")==28
