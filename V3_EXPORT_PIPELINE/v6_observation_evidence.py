"""Reaudit V6.1 monitor evidence and verify a separate ratified UK development fixture."""

import csv
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
import json
import math
from pathlib import Path
import re
from time import perf_counter, process_time
from statistics import fmean

import numpy as np
from rasterio.io import MemoryFile

from .contract import ROOT, digest, utc
from .v6_surface_gefs import decode_sample, interval_mean
from .v6_surface_pilot import OUT as PARENT, clock_bins, diagnostic_summary, pilot_schedule, write_csv, write_json
from .v6_surface_sources import BoundedCache, DAY, HOUR, native_cell, read_station


OUT = ROOT / "experiments/AIRQ_ASTRA_V6_2_OBSERVATION_QUALITY_20261201"
PROTOCOL = OUT / "AIRQ_ASTRA_V6_2_OBSERVATION_PROTOCOL.json"
QUARTER = timedelta(minutes=15)
PM = "PM<sub>2.5</sub> particulate matter (Hourly measured)"
COMPLEMENTARY = ("Nitrogen dioxide", "Ozone")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def cache_index(path):
    """Map receipt SHA to cache body without modifying the earlier run."""
    rows = {}
    for receipt_file in path.glob("*.json"):
        receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
        rows[receipt["sha256"]] = (receipt_file.with_suffix(".body"), receipt)
    return rows


def payload(index, sha, kind):
    path, receipt = index[sha]
    if receipt["request_class"] != kind or digest(path) != sha or path.stat().st_size != receipt["bytes_received"]:
        raise ValueError("Cached source bytes do not match the declared receipt")
    return path.read_bytes(), receipt


def inferred_complete_hours(samples):
    """Sensitivity only. Treat exact quarter-hour timestamps as interval ends."""
    groups = defaultdict(set)
    for row in samples:
        end, value = row["time"], row["value"]
        if end.second==0 and end.microsecond==0 and end.minute%15==0 and value is not None and value>=0:
            groups[(row["sensor"], end)].add(value)
    blocks = defaultdict(dict)
    for (sensor, end), values in groups.items():
        if len(values)==1:
            start = end-QUARTER
            hour = start.replace(minute=0, second=0, microsecond=0)
            blocks[(sensor,hour)][start.minute] = next(iter(values))
    return {key:fmean(ticks.values()) for key,ticks in blocks.items() if set(ticks)=={0,15,30,45}}


def constant_runs(samples, minimum):
    """Detect exact repeats on a consecutive quarter-hour clock. Do not change masks."""
    counts, end_before, value_before, length = Counter(), None, None, 0
    ordered = sorted((r["sensor"],r["time"],r["value"]) for r in samples if r["value"] is not None)
    active_sensor = None
    for sensor,end,value in ordered:
        if (sensor==active_sensor and end_before is not None and end-end_before==QUARTER and value==value_before):
            length += 1
        else:
            if length>=minimum:
                counts["zero_runs" if value_before==0 else "nonzero_runs"] += 1
            active_sensor, length = sensor, 1
        end_before,value_before=end,value
    if length>=minimum:
        counts["zero_runs" if value_before==0 else "nonzero_runs"] += 1
    return counts


def reaudit_india(scope, index, protocol):
    receipts = json.loads((PARENT/"station_object_receipts.json").read_text(encoding="utf-8"))
    parent = read_csv(PARENT/"AIRQ_ASTRA_V6_PILOT_DATASET_MANIFEST.csv")
    by_station, quality = {}, []
    for st in scope["stations"]:
        sid = str(st["id"])
        samples, objects = [], receipts[sid]["objects"]
        for object_row in objects:
            blob, provenance = payload(index, object_row["sha256"], "station_archive")
            if not provenance["url"].endswith("/"+object_row["key"]):
                # S3 bucket root supplies the slash before the complete key.
                raise ValueError("Station object receipt does not identify the cached path")
            decoded, columns = read_station(blob,st["id"])
            if len(decoded)!=object_row["pm25_rows"]:
                raise ValueError("Station archive row count changed")
            if {"date_from","date_to","calibration_flag","maintenance_flag","published_at"} & set(columns):
                raise ValueError("Station schema no longer matches the registered evidence classification")
            samples.extend(decoded)
        original, conflicts = clock_bins(samples)
        assumed = inferred_complete_hours(samples)
        threshold = protocol["tamil_nadu_cached_reaudit"]["constant_run_threshold_observations"]
        runs = constant_runs(samples,threshold)
        quality.append(dict(station_id=sid,archive_objects_verified=len(objects),source_pm25_rows=len(samples),
            exact_zero_source_rows=sum(r["value"]==0 for r in samples),conflicting_timestamps=conflicts,
            exact_quarter_clock_rows=sum(r["time"].minute%15==0 and r["time"].second==0 and r["time"].microsecond==0 for r in samples),
            exact_constant_zero_runs_24_ticks=runs["zero_runs"],
            exact_constant_nonzero_runs_24_ticks=runs["nonzero_runs"],retrospective_hourly_observations=0,operational_observations=0))
        by_station[sid] = original, assumed
    rows = []
    for old in parent:
        begin, end = utc(old["target_start_utc"]), utc(old["target_end_exclusive_utc"])
        original,assumed=by_station[old["station_openaq_id"]]
        original_hours,original_mean=diagnostic_summary(original,begin,end)
        hours,mean=diagnostic_summary(assumed,begin,end)
        if (original_hours!=int(old["station_archive_clock_bins"]) or
            (original_mean is None) != (old["station_archive_candidate_mean"]=="") or
            (original_mean is not None and not math.isclose(original_mean,float(old["station_archive_candidate_mean"]),abs_tol=1e-10))):
            raise ValueError("V6.1 archive diagnostics did not reproduce")
        tier = "EXPLORATORY_ONLY" if original_mean is not None else "INSUFFICIENT_DIAGNOSTIC_SUPPORT"
        rows.append(dict(station_id=old["station_openaq_id"],issue_utc=old["issue_utc"],lead_hours=old["lead_hours"],
            start_utc=old["target_start_utc"],end_exclusive_utc=old["target_end_exclusive_utc"],
            occupied_clock_bins=original_hours,clock_bin_target_candidate=int(original_mean is not None),
            assumed_quarter_hour_supported_hours=hours,assumed_end_label_sensitivity_candidate=int(mean is not None),
            evidence_tier=tier,pilot_v6_1_target_mask=old["verified_target_mask"],
            retrospective_target_mask=0,operational_history_mask=0,
            pm25_bound_and_qc_status="UNVERIFIED_ORIGINAL_INTERVAL_AND_QC"))
    return rows,quality


def defra_time(day, clock):
    match = re.fullmatch(r"(\d\d):(00)(?::00)?",clock.strip())
    if not match or int(match[1])>24:
        raise ValueError("Expected an integral GMT hour-ending timestamp")
    base = datetime.strptime(day.strip().replace("/","-"),"%d-%m-%Y").replace(tzinfo=UTC)
    return base + int(match[1])*HOUR


def hour_sets(schedule):
    return {issue+h*HOUR for issue in schedule for h in range(1,73)}


def read_defra(body, site, ends):
    """Read only scheduled outcomes under the file's explicit clock and ratification legend."""
    lines = iter(csv.reader(body.decode("utf-8-sig").splitlines()))
    intro = [next(lines) for _ in range(5)]
    if (intro[1][0].strip()!="All Data GMT hour ending" or
        re.sub(r"\s+","",",".join(intro[2])).lower()!="status:r=ratifiedp=provisional,p*=assupplied" or
        len(intro[3])<3 or intro[3][2]!=site["name"] or intro[4][:2]!=["Date","time"]):
        raise ValueError("Unexpected Defra site, status or timestamp declaration")
    labels = (PM, *COMPLEMENTARY)
    columns = {}
    for label in labels:
        chosen = [i for i,v in enumerate(intro[4]) if v==label]
        if len(chosen)!=1 or intro[4][chosen[0]+1:chosen[0]+3]!=["status","unit"]:
            raise ValueError(f"No unique official hours/status/units column for {label}")
        columns[label] = chosen[0]
    outputs = {}
    counts = defaultdict(Counter)
    for row in lines:
        if not row or not row[0].strip():
            continue
        end = defra_time(row[0],row[1])
        if end not in ends:
            continue
        if end in outputs:
            raise ValueError("Duplicate UK-AIR hour")
        values = {}
        for label,i in columns.items():
            status,unit=row[i+1].strip(),row[i+2].strip().lower().replace("μ","µ")
            counts[label][status or "missing_status"] += 1
            if status!="R":
                continue
            normalised = re.sub(r"[\s^·]", "", unit.replace("µ","u")).replace("³","3")
            if normalised not in {"ugm-3","ugm-3(ref.eq)","ug/m3","ug/m3(ref.eq)"}:
                raise ValueError(f"Unverified Defra {label} unit {unit!r}")
            try:
                value=float(row[i])
            except ValueError:
                counts[label]["ratified_missing_value"] += 1
                continue
            if math.isfinite(value):
                values[label]=value
        outputs[end]=values
    return outputs,counts,intro[0][0]


def replay_forecast_points(index, forecasts, sites):
    chemistry, weather = {}, {}
    stations=[{"id":s["code"],"lat":s["lat"],"lon":s["lon"]} for s in sites]
    for row in forecasts:
        if row["delivery_verified"]!="True":
            continue
        if row["subset_status"]=="VERIFIED_ORIGINAL_3H" and row["source"]=="NOAA GEFS-Aerosols NODD":
            if utc(json.loads(row["publication_evidence"])["latest_original_object_mtime_utc"])>utc(row["issue_utc"])-timedelta(minutes=15):
                raise ValueError("Late GEFS receipt")
            evidence = json.loads(row["content_hashes"])
            cycle=utc(row["cycle_utc"])
            if set(map(int,evidence))!=set(range(6,79,3)):
                raise ValueError("Incomplete original GEFS interval support")
            points={}
            for lead,proof in evidence.items():
                blob,_=payload(index,proof["grib_sha256"],"chemistry_grib_message")
                points[int(lead)],_=decode_sample(blob,stations,cycle,int(lead))
            for station in stations:
                sid=station["id"]
                for lead in (24,48,72):
                    hours=range(6+lead-24,6+lead+1,3)
                    chemistry[row["issue_utc"],sid,lead]=interval_mean([points[hour][sid] for hour in hours])
        if row["subset_status"]=="VERIFIED_ORIGINAL" and row["source"]=="NOAA GFS NODD":
            issue,cycle=utc(row["issue_utc"]),utc(row["cycle_utc"])
            if utc(row["publication_evidence"])>issue-timedelta(minutes=15):
                raise ValueError("Late GFS receipt")
            step=int(row["forecast_hours"])
            if step not in (12,36,60):
                raise ValueError("GFS anchor differs from the documented context")
            lead=step+12
            for variable,sha in json.loads(row["content_hashes"]).items():
                blob,_=payload(index,sha,"weather_grib_message")
                with MemoryFile(blob,ext=".grib2") as memory, memory.open() as original:
                    tags=original.tags(1)
                    if (original.count!=1 or not np.allclose(original.res,[.25,.25]) or
                        int(tags["GRIB_REF_TIME"].split()[0])!=int(cycle.timestamp()) or
                        int(tags["GRIB_VALID_TIME"].split()[0])!=int((cycle+step*HOUR).timestamp())):
                        raise ValueError("GFS weather field grid or sampling changed")
                    for s,val in zip(sites,original.sample([(s["lon"],s["lat"]) for s in sites]),strict=True):
                        value=float(val[0])
                        if not math.isfinite(value):
                            raise ValueError("Missing sampled weather anchor")
                        weather.setdefault((row["issue_utc"],s["code"],lead),{})[variable]=value
    return chemistry,weather


def uk_panel(protocol, index, schedule, forecasts):
    section=protocol["defra_development_probe"]
    cache=BoundedCache(OUT/"cache",section["max_combined_response_bytes"])
    ends=hour_sets(schedule)
    rows,source_stats=[],[]
    chemistry,weather=replay_forecast_points(index,forecasts,section["sites"])
    for site in section["sites"]:
        body,receipt=cache.get(site["source_url"],section["max_file_response_bytes"],request_class="defra_2025_development_csv")
        fields,counts,revision=read_defra(body,site,ends)
        tally={k:sum(k in hour for hour in fields.values()) for k in (PM,*COMPLEMENTARY)}
        source_stats.append(dict(site_code=site["code"],network_id=site["network_id"],source_sha256=receipt["sha256"],
            published_file_description=revision,required_hourly_intervals=len(ends),retrospective_pm25_hours=tally[PM],
            retrospective_nitrogen_dioxide_hours=tally["Nitrogen dioxide"],retrospective_ozone_hours=tally["Ozone"],
            operational_hours=0,csv_bytes=len(body),status_histograms=json.dumps(counts)))
        _,_,lat,lon=native_cell(site["lat"],site["lon"])
        for issue in schedule:
            for h in (24,48,72):
                end=issue+h*HOUR
                values=[fields.get(end-i*HOUR,{}).get(PM) for i in range(24)]
                available=[v for v in values if v is not None]
                key=issue.isoformat(),site["code"],h
                valid=len(available)>=18
                wx=weather.get(key,{})
                rows.append(dict(site_code=site["code"],network_id=site["network_id"],issue_utc=key[0],
                    lead_hours=h,start_utc=(end-DAY).isoformat(),end_exclusive_utc=end.isoformat(),
                    retrospective_target_mask=int(valid),ratified_hour_count=len(available),
                    pm25_ug_m3=fmean(available) if valid else None,operational_monitor_history_mask=0,
                    verified_issued_gefs_mask=int(key in chemistry),gefs_pmtf_ug_m3=chemistry.get(key),
                    verified_issued_gfs_anchor_mask=int(set(wx)=={"u","v","pblh"}),gfs_u_ms=wx.get("u"),gfs_v_ms=wx.get("v"),
                    gfs_pblh_m=wx.get("pblh"),grid_lat=lat,grid_lon=lon,source_asset_sha256=receipt["sha256"]))
    return rows,source_stats,cache


def run():
    start,cpu=perf_counter(),process_time()
    if digest(PROTOCOL)!=(OUT/"protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("The separate V6.2 protocol has changed after sealing")
    protocol=json.loads(PROTOCOL.read_text(encoding="utf-8"))
    registry=json.loads((ROOT/"V3A_EXPERIMENT_REGISTRY.json").read_text(encoding="utf-8"))
    parent_entry=registry["v6_surface_pm25_feasibility"]
    for relative,expected in parent_entry["artifacts_sha256"].items():
        if digest(ROOT/relative)!=expected:
            raise ValueError(f"V6.1 input changed: {relative}")
    scope=json.loads((PARENT/"pilot_scope.json").read_text(encoding="utf-8"))
    schedule=pilot_schedule(scope)
    ledger=cache_index(PARENT/"cache")
    india,india_stats=reaudit_india(scope,ledger,protocol)
    forecasts=read_csv(PARENT/"AIRQ_ASTRA_V6_FORECAST_AVAILABILITY_AUDIT.csv")
    uk,uk_stats,cache=uk_panel(protocol,ledger,schedule,forecasts)
    assert len(india)==252 and len(uk)==84 and len({(r["site_code"],r["issue_utc"],r["lead_hours"]) for r in uk})==84
    assert sum(int(r["retrospective_target_mask"]) for r in india)==0
    outputs={"AIRQ_ASTRA_V6_2_TAMIL_NADU_TIERS.csv":india,"india_cached_quality.csv":india_stats,
        "AIRQ_ASTRA_V6_2_SOUTH_COAST_DEVELOPMENT.csv":uk,"south_coast_source_audit.csv":uk_stats}
    for file,rows in outputs.items():
        write_csv(OUT/file,rows)
    result=dict(status="MEASURED_DATA_FEASIBILITY_ONLY",
        india=dict(cached_archive_rows=sum(r["source_pm25_rows"] for r in india_stats),
            receipt_objects_verified=sum(r["archive_objects_verified"] for r in india_stats),
            scheduled_rows=len(india),exploratory_windows=sum(r["clock_bin_target_candidate"] for r in india),
            exact_quarter_assumption_windows=sum(r["assumed_end_label_sensitivity_candidate"] for r in india),
            retrospective_target_windows=0,operational_history_windows=0),
        united_kingdom=dict(scheduled_rows=len(uk),retrospective_pm25_hours=sum(r["retrospective_pm25_hours"] for r in uk_stats),
            eligible_target_windows=sum(r["retrospective_target_mask"] for r in uk),
            issued_chemistry_windows=sum(r["verified_issued_gefs_mask"] for r in uk),
            paired_issued_chemistry_target_windows=sum(r["verified_issued_gefs_mask"]*r["retrospective_target_mask"] for r in uk),
            issued_weather_anchor_windows=sum(r["verified_issued_gfs_anchor_mask"] for r in uk),
            operational_history_windows=0),
        resources=dict(wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
            new_defra_body_bytes=cache.received,new_station_cache_body_bytes=0,new_forecast_body_bytes=0,
            uk_cache_hits_on_audit=cache.cache_hits),
        artifact_sha256={name:digest(OUT/name) for name in outputs})
    write_json(OUT/"quality_counts.json",result)
    print(json.dumps(result|{"artifact_sha256":None}))


if __name__=="__main__":
    run()
