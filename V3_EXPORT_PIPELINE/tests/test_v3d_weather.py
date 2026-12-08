from datetime import timedelta

import numpy as np
import pytest

from V3_EXPORT_PIPELINE.contract import read_json, utc
from V3_EXPORT_PIPELINE.v3d_gfs_source import CONFIG, V3C, cycle_at, decode, logged_delivery
from V3_EXPORT_PIPELINE.v3d_weather import aggregate, columns


def test_cycle_leads_inside_target_and_frozen_date_block():
    config = read_json(CONFIG)
    issue = utc("2023-08-23T00:00:00Z")
    cycle = cycle_at(issue, config)
    assert cycle == issue - timedelta(hours=12)
    assert [cycle+timedelta(hours=t)-issue for t in config["lead_hours"]] == [
        timedelta(hours=h) for h in (12,60,108)]
    with pytest.raises(ValueError):
        cycle_at(utc("2024-01-01T00:00:00Z"),config)
    with pytest.raises(ValueError):
        cycle_at(issue, dict(config,lead_hours=[132]))


def test_v3c_wind_parser_replays_exact_reference_and_resolution():
    raw = (V3C/"gfs_wind_2022081918.nc").read_bytes()
    cycle = utc("2022-08-19T18:00:00Z")
    lat, lon, fields = decode(raw,cycle,24,6,include_rain=False)
    assert fields.shape == (2,24,18)
    assert np.allclose(np.abs(np.diff(lat)), .25)
    assert np.allclose(np.abs(np.diff(lon)), .25)
    with pytest.raises(ValueError):
        decode(raw,cycle,72,6,include_rain=False)


def test_delivery_requires_every_original_field():
    config = read_json(CONFIG)
    row = dict(status="MEASURED", delivery={"assets":{"24":{"verified":True},"72":{"verified":True}}})
    assert not logged_delivery(row,config)
    row["delivery"]["assets"]["120"] = {"verified":True}
    assert logged_delivery(row,config)


def test_aggregate_keeps_vector_cancellation_speed_and_sampled_rain_separate():
    fields = np.array([(3,4,1),(-3,-4,2),(0,0,3)],dtype=np.float32).reshape(3,3,1,1)
    assert np.allclose(aggregate(fields).ravel(),[0,0,10/3,np.log1p(6)])
    arms = columns(7)
    assert set(arms["lagged_era5_gfs"]) == set(arms["lagged_era5"]) | set(arms["gfs_transport_rain"])
    assert set(arms["gfs_transport_rain"])-set(arms["gfs_transport"]) == {11}
