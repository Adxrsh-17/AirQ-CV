from datetime import timedelta

import numpy as np
import pytest

from V3_EXPORT_PIPELINE.contract import HERE, Grid, digest, read_json, utc
from V3_EXPORT_PIPELINE.v3a_baselines import issues, pattern_metrics
from V3_EXPORT_PIPELINE.v3a_dataset import histories
from V3_EXPORT_PIPELINE.v3a_lineage_recovery import verify_zero_support
from V3_EXPORT_PIPELINE.v3a_multiyear import schedule, slot
from V3_EXPORT_PIPELINE.v3a_multiyear_baselines import load_protocol


def test_multiyear_calendar_keeps_boundary_rows_but_uses_full_windows():
    cfg = read_json(HERE/"pilot.json")
    rows = list(schedule(cfg))
    assert len(rows) == len({slot(row) for row in rows}) == 4*438
    gases = [row for row in rows if row["product"] == "NO2"]
    assert gases[0]["start"] == "2019-01-01T00:00:00Z"
    assert gases[-1]["end"] == "2024-12-30T00:00:00Z"
    assert any(row["start"] == "2023-12-31T00:00:00Z" and row["end"] == "2024-01-05T00:00:00Z" for row in gases)
    assert all(a["end"] == b["start"] for a,b in zip(gases, gases[1:]))
    weather = [row for row in rows if row["kind"] == "weather"]
    for gas, wx in zip(gases, weather, strict=True):
        assert gas["start"] == wx["issue"]
        assert utc(wx["issue"]) - utc(wx["end"]) == timedelta(days=cfg["weather"]["latency_assumption_days"])


def test_late_older_release_only_fills_uncovered_cells():
    first = utc("2023-01-01T00:00:00Z")
    dates = [first+timedelta(days=5*i) for i in range(5)]
    gas = np.full((5,3,1,2), np.nan, np.float32)
    gas[0,0,0] = [2,3]
    gas[1,0,0] = [4,np.nan]
    values, anchors = histories(dict(gas=gas, dates=dates, ready={(0,0):dates[3],(1,0):dates[2]}))
    np.testing.assert_array_equal(anchors[1:4,0,0], [[-1,-1],[1,-1],[1,0]])
    np.testing.assert_array_equal(values[3,0,0], [4,3])


def test_split_requires_issue_and_whole_target_interval_within_year():
    config=read_json(HERE/"pilot.json")
    dates=[utc(row["start"]) for row in schedule(config) if row["product"]=="NO2"]
    data=dict(dates=dates,gas=np.ones((len(dates),3,1,1)),weather=dict.fromkeys(range(len(dates))),
              ready={(i,0):start+timedelta(days=15) for i,start in enumerate(dates)})
    for fold in load_protocol()["folds"]:
        cutoff=utc(fold["outer_fit_cutoff_utc"])
        end=utc(fold["outer_validation_end_exclusive_utc"])
        for horizon in (5,10,15,30,60,120):
            training=issues(data,0,horizon,fit_cutoff=cutoff)
            validation=issues(data,0,horizon,after=cutoff,before=end)
            assert training.size and validation.size
            assert max(dates[i]+timedelta(days=horizon+10) for i in training)<=cutoff
            assert all(cutoff<=dates[i] and dates[i]+timedelta(days=horizon)<=end for i in validation)


def test_pattern_scores_distinguish_spatial_and_temporal_bias():
    observed=np.array([[[1.,2.]],[[2.,3.]],[[3.,4.]]])
    mask=np.ones_like(observed,bool)
    shifted=observed+np.arange(3)[:,None,None]*5
    scores=pattern_metrics(observed,shifted,mask)
    assert scores["spatial_pattern_r2"]==1.0 and scores["temporal_anomaly_r2"]<0


def test_lineage_repair_requires_zero_support_in_every_field(tmp_path):
    grid=Grid(crs="EPSG:6933",height=2,width=2,transform=(5000,0,10000,0,-5000,10000))
    file=tmp_path/"orbit.npz"
    shape=(2,*grid.shape)
    values=np.full(shape,np.nan,np.float32)
    valid=np.zeros(shape,bool)
    counts=np.zeros(shape,np.uint16)
    np.savez(file,values=values,valid=valid,contributor_count=counts)
    verify_zero_support(file,["column","diagnostic"],grid,digest(file))
    values[1,0,0]=0
    valid[1,0,0]=True
    counts[1,0,0]=1
    np.savez(file,values=values,valid=valid,contributor_count=counts)
    with pytest.raises(ValueError,match="zero accepted contribution"):
        verify_zero_support(file,["column","diagnostic"],grid,digest(file))
