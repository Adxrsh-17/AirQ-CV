from datetime import UTC, datetime, timedelta
import gzip
import json

import pytest

from V3_EXPORT_PIPELINE.v6_surface_pilot import SCOPE, assemble, clock_bins, diagnostic_summary, pilot_schedule, verify_manifest, wind_pair
from V3_EXPORT_PIPELINE.v6_surface_gefs import interval_mean, total_pmtf_range
from V3_EXPORT_PIPELINE.v6_surface_sources import geos_metadata, geos_values, grib_ranges, native_cell, read_station


def test_prespecified_panel_and_fail_closed_masks():
    scope = json.loads(SCOPE.read_text(encoding="utf-8"))
    schedule = pilot_schedule(scope)
    assert len(schedule) == 14
    assert all(issue.hour == 0 and issue.year == 2025 for issue in schedule)
    roster = {s["id"]: ([], dict(expected=22, objects=[], columns=[])) for s in scope["stations"]}
    records, quality, pairs = assemble(scope, schedule, roster, {}, {})
    assert len(records) == len({(r["issue_utc"], r["station_openaq_id"], r["lead_hours"]) for r in records}) == 252
    assert len(quality) == 6 and not pairs
    assert all(not (r["verified_target_mask"] or r["verified_ctm_mask"] or
                    r["verified_monitor_history_mask"] or r["met_anchor_mask"]) for r in records)
    csv_records = [{**{k: str(v) for k,v in row.items()}, "gefs_pmtf_causal_mask":"0"} for row in records]
    assert verify_manifest(scope, schedule, csv_records, [])["rows"]==252
    csv_records[0]["verified_target_mask"] = "1"
    with pytest.raises(ValueError, match="Unverified monitoring"):
        verify_manifest(scope, schedule, csv_records, [])
    scope["issue_blocks"][0]["first_utc"] = "2026-12-01"
    with pytest.raises(ValueError, match="2025 development"):
        pilot_schedule(scope)


def test_archive_parse_timezone_parameter_and_negative_values():
    header = "location_id,sensor_id,datetime,parameter,units,value\n"
    row = "15,29,2025-09-16T05:30:00+05:30,pm25,µg/m³,-2\n"
    body = gzip.compress((header+row).encode("utf-8"))
    result, columns = read_station(body, 15)
    assert result[0]["time"] == datetime(2025, 9, 16, tzinfo=UTC)
    assert result[0]["value"] == -2 and "quality_flag" not in columns
    delivered = gzip.compress((header.replace("sensor_id", "sensors_id")+row).encode("utf-8"))
    assert read_station(delivered, 15)[0] == result
    with pytest.raises(ValueError, match="location"):
        read_station(body, 1)


def test_timestamp_bins_reject_conflicts_and_dont_merge_sensors():
    start = datetime(2025, 9, 16, tzinfo=UTC)
    rows = [dict(sensor="1", time=start+timedelta(hours=i), value=4) for i in range(19)]
    rows += [dict(sensor="1", time=start, value=10), dict(sensor="2", time=start, value=3)]
    bins, conflicts = clock_bins(rows)
    assert conflicts == 1
    assert diagnostic_summary(bins, start, start+timedelta(days=1)) == (19, None)
    assert diagnostic_summary(bins, start+timedelta(hours=1), start+timedelta(days=1)) == (18, 4)
    assert diagnostic_summary(bins, start+timedelta(hours=2), start+timedelta(days=1)) == (17, None)


def test_geos_clock_and_array_checks():
    cycle = datetime(2025, 9, 15, 9, tzinfo=UTC)
    issue = datetime(2025, 9, 16, tzinfo=UTC)
    das = b'''Attributes {
 String title "GEOS-CF (Composition Forecast)";
 Float32 resolution 0.25;
 Float32 resolution 0.25;
 time {
 String grads_step "60mn";
 String minimum "09:30z15sep2025";
 String maximum "08:30z20sep2025";
 String grads_size "120";
 }
 pm25_rh35 { String long_name "data (ug m-3)"; }
 }'''
    assert geos_metadata(das, cycle, issue)[:2] == (15, 120)
    with pytest.raises(ValueError, match="does not span"):
        geos_metadata(das, cycle, datetime(2025, 9, 19, tzinfo=UTC))
    values = b'pm25_rh35, [2][1][1][1]\n[0][0][0], 11\n[1][0][0], 1e15\n'
    assert geos_values(values, 2) == [11, None]
    with pytest.raises(ValueError):
        geos_values(values, 3)


def test_gfs_message_identity_and_direction():
    cycle = datetime(2025, 9, 15, 18, tzinfo=UTC)
    idx = b'1:0:d=2025091518:UGRD:10 m above ground:12 hour fcst:\n2:10:d=2025091518:X:surface:12 hour fcst:'
    assert list(grib_ranges(idx, cycle, 12, {"u": ["UGRD", "10 m above ground"]}, 40)) == [("u", 0, 9)]
    with pytest.raises(ValueError, match="Expected one"):
        list(grib_ranges(idx, cycle, 36, {"u": ["UGRD", "10 m above ground"]}, 40))
    dst, src = {"id":1, "lat": 13, "lon":80.1}, {"id":2, "lat":13, "lon":80}
    assert wind_pair(dst, [src], {"u":2, "v":0})[0] == 2
    assert wind_pair(dst, [src], {"u":-2, "v":0})[0] == ""
    assert native_cell(13.1662, 80.2584) == native_cell(13.1278, 80.2642)


def test_total_pmtf_excludes_dust_sea_salt_and_coarse_matter():
    cycle = datetime(2025, 9, 15, 18, tzinfo=UTC)
    index = b'''1:0:d=2025091518:PMTF:surface:12 hour fcst:aerosol=Dust dry:aerosol_size <2.5e-06:
2:10:d=2025091518:PMTF:surface:12 hour fcst:aerosol=Total aerosol:aerosol_size <2.5e-06:
3:30:d=2025091518:PMTC:surface:12 hour fcst:aerosol=Total aerosol:aerosol_size <1e-05:'''
    assert total_pmtf_range(index, cycle, 12, 99) == (10, 29)
    with pytest.raises(ValueError, match="No unique"):
        total_pmtf_range(index, cycle, 15, 99)
    assert interval_mean(list(range(9))) == 4
    with pytest.raises(ValueError):
        interval_mean(list(range(8)))
