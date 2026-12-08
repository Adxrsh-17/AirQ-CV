"""Assemble the registered V6 surface development panel without fitting or scoring."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import UTC, date, datetime, timedelta
from io import StringIO
import json
import math
from email.utils import parsedate_to_datetime
import re
from time import perf_counter, process_time

import numpy as np

from .contract import ROOT, digest, utc
from .v3a_dataset import atomic
from .v6_surface_sources import (
    BoundedCache, COLLECTION, DAY, HOUR, OPENAQ, geos_fetch, geos_metadata, geos_origin_files,
    gfs_listing, gfs_points, native_cell, nccs_cycle, op_object, read_station, s3_listing,
)


OUT = ROOT / "experiments/AIRQ_ASTRA_V6_SURFACE_PILOT_20261201"
SCOPE = OUT / "pilot_scope.json"


def write_csv(path, rows):
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, buffer.getvalue())


def write_json(path, value):
    atomic(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def pilot_schedule(scope):
    if (len(scope["stations"]) != 6 or len({s["id"] for s in scope["stations"]}) != 6 or
        scope["horizon_hours"] != [24, 48, 72] or len(scope["issue_blocks"]) != 2 or
        scope["history_hours"] != 24 or scope["verified_hour_threshold"] != 18 or
        not 0 < scope["payload_limit_bytes"] <= 100_000_000):
        raise ValueError("Scope does not match the registered V6 bounds")
    schedule = {}
    for block in scope["issue_blocks"]:
        base = datetime.fromisoformat(block["first_utc"]).replace(tzinfo=UTC)
        if block["days"] != 7 or base.time() != datetime.min.time() or base.year != 2025:
            raise ValueError("Only the registered 2025 development UTC blocks are eligible")
        for day in range(block["days"]):
            schedule[base + day*DAY] = block["season"]
    if len(schedule) != 14 or len(set(schedule.values())) != 2:
        raise ValueError("Pilot schedule must have 14 issues in two seasonal blocks")
    return dict(sorted(schedule.items()))


def probe_station(cache, station, issues):
    sid = station["id"]
    days = sorted({(issue + delta*DAY).date() for issue in issues for delta in (-1, 0, 1, 2, 3)})
    months, tables, all_rows = {}, set(), []
    failures, objects = [], []
    for day in days:
        key = op_object(sid, day)
        prefix = key.rsplit("/", 1)[0] + "/"
        try:
            if prefix not in months:
                months[prefix], _ = s3_listing(cache, OPENAQ, prefix, 40)
            entry = months[prefix].get(key)
            if entry is None:
                failures.append(f"{day}: object absent")
                continue
            body, receipt = cache.get(OPENAQ + key, 25_000, headers={"If-Match": entry["etag"]},
                                      request_class="station_archive")
            if (receipt["response_headers"]["ETag"] != entry["etag"] or len(body) != entry["size"]):
                raise ValueError("Station archive object identity mismatch")
            rows, columns = read_station(body, sid)
            for row in rows:
                if any(row[key] is not None and abs(row[key]-station[key]) > .005 for key in ("lat","lon")):
                    raise ValueError("OpenAQ measurement coordinates diverge from the pinned location")
                row["archive_sha256"] = receipt["sha256"]
            all_rows.extend(rows)
            tables.update(columns)
            objects.append(dict(day=day.isoformat(), key=key, sha256=receipt["sha256"],
                                archive_last_modified_utc=entry["last_modified"].isoformat(),
                                first_retrieved_utc=receipt["first_retrieved_utc"], pm25_rows=len(rows)))
        except (ValueError, OSError, EOFError) as exc:
            failures.append(f"{day}: {str(exc)[:140]}")
    return all_rows, dict(expected=len(days), objects=objects, columns=sorted(tables), failures=failures)


def clock_bins(rows):
    """Archive diagnostic only. Aggregate by timestamp bin with no cross-sensor averaging."""
    samples = defaultdict(set)
    for row in rows:
        if row["value"] is not None and row["value"] >= 0:
            samples[(row["sensor"], row["time"])].add(row["value"])
    bins = defaultdict(list)
    conflicts = 0
    for (sensor, time), values in samples.items():
        if len(values) == 1:
            bins[(sensor, time.replace(minute=0, second=0, microsecond=0))].append(next(iter(values)))
        else:
            conflicts += 1
    return {key: float(np.mean(values)) for key, values in bins.items()}, conflicts


def diagnostic_summary(bins, start, stop):
    per_sensor = defaultdict(list)
    for (sensor, hour), value in bins.items():
        if start <= hour < stop:
            per_sensor[sensor].append(value)
    if len(per_sensor) != 1:
        return len(set(hour for (_, hour) in bins if start <= hour < stop)), None
    values, = per_sensor.values()
    return len(values), float(np.mean(values)) if len(values) >= 18 else None


def wind_pair(station, neighbours, weather):
    """Represent direction plausibility only; monitor publication is a separate gate."""
    speed = math.hypot(weather["u"], weather["v"])
    if speed < .5:
        return "", None, None
    best = None
    for neighbour in neighbours:
        if neighbour["id"] == station["id"]:
            continue
        east = (station["lon"]-neighbour["lon"]) * math.cos(math.radians(station["lat"])) * 111.195
        north = (station["lat"]-neighbour["lat"]) * 111.195
        distance = math.hypot(east, north)
        if not 0 < distance <= 50:
            continue
        alignment = (east * weather["u"] + north * weather["v"]) / (distance * speed)
        travel_hours = distance * 1000 / speed / 3600
        if alignment >= .707 and travel_hours <= 6 and (best is None or alignment > best[0]):
            best = (alignment, neighbour["id"], travel_hours)
    return (best[1], best[0], best[2]) if best else ("", None, None)


def audit_weather(cache, scope, schedule):
    section = scope["gfs"]
    leads = section["ledger_forecast_hours"]
    audit, samples = [], {}
    for issue in schedule:
        cycle = issue - (24-section["previous_cycle_utc_hour"])*HOUR
        try:
            assets, listing_digest = gfs_listing(cache, cycle, issue, leads, section["min_delivery_margin_minutes"])
        except (ValueError, OSError) as exc:
            assets, listing_digest = {}, ""
            listing_error = str(exc)
        else:
            listing_error = ""
        for lead in leads:
            asset = assets.get(lead)
            stamp = asset["last_modified"] if asset else None
            row = dict(source="NOAA GFS NODD", issue_utc=issue.isoformat(), cycle_utc=cycle.isoformat(),
                       forecast_hours=lead, start_valid_utc=(cycle + lead*HOUR).isoformat(),
                       end_valid_exclusive_utc="", metadata_present=bool(asset),
                       delivery_verified=bool(asset and asset["eligible"]),
                       publication_evidence=stamp.isoformat() if stamp else "",
                       subset_status="NOT_SAMPLED", content_hashes="", url=asset["url"] if asset else "",
                       notes=listing_error, metadata_sha256=listing_digest,
                       provider_object_etag=asset["etag"] if asset else "")
            if issue.date().isoformat() in section["sample_issue_days"] and lead != leads[-1]:
                try:
                    field, hashes = gfs_points(cache, asset or {"eligible": False}, cycle, lead,
                                               section["fields"], scope["stations"])
                    samples[(issue, lead)] = field
                    row.update(subset_status="VERIFIED_ORIGINAL", content_hashes=json.dumps(hashes),
                               notes="Instantaneous 10 m wind and boundary-layer height")
                except (ValueError, OSError, KeyError) as exc:
                    row.update(subset_status="FAILED", notes=str(exc)[:400])
            audit.append(row)
    return audit, samples


def audit_geos(cache, scope, schedule):
    audit, data = [], {}
    for issue in schedule:
        cycle = issue - (24-scope["geo"]["previous_cycle_utc_hour"])*HOUR
        endpoint = nccs_cycle(cycle)
        row = dict(source="GEOS-CF v2", issue_utc=issue.isoformat(), cycle_utc=cycle.isoformat(),
                   forecast_hours=120, start_valid_utc="", end_valid_exclusive_utc="",
                   metadata_present=False, delivery_verified=False, publication_evidence="",
                   subset_status="NOT_SAMPLED", content_hashes="", url=endpoint + ".das",
                   notes="", metadata_sha256="", provider_object_etag="")
        try:
            das, receipt = cache.get(endpoint + ".das", 16_000)
            offset, count, import_note = geos_metadata(das, cycle, issue)
            row.update(forecast_hours=count, start_valid_utc=cycle.isoformat(),
                       end_valid_exclusive_utc=(cycle + count*HOUR).isoformat(),
                       metadata_present=True, metadata_sha256=receipt["sha256"])
            cells, errors, hashes = {}, [], {}
            for station in scope["stations"]:
                j, i, _, _ = native_cell(station["lat"], station["lon"])
                if (j, i) not in cells:
                    try:
                        cells[j, i], hashes[f"{j},{i}"] = geos_fetch(
                            cache, endpoint, offset, j, i, scope["geo"]["max_point_payload_bytes"])
                    except (ValueError, OSError) as exc:
                        cells[j, i] = None
                        if str(exc) not in errors:
                            errors.append(str(exc))
                values = cells[j, i]
                if values is not None:
                    data[(issue, station["id"])] = values
            status = "ARCHIVE_DIAGNOSTIC" if len(hashes) == len(cells) else "PARTIAL" if hashes else "FAILED"
            evidence = {}
            try:
                folder, ends = geos_origin_files(cycle, issue)
                listing, original = cache.get(folder, 100_000)
                names = re.findall(r'class="link"><a href="([^"]+)"', listing.decode("utf-8"))
                relevant = [n for n in names if f".{COLLECTION}.{cycle:%Y%m%d_%H}z%2B" in n]
                evidence["origin_index_sha256"] = original["sha256"]
                observed = {n.split("%2B")[1].split(".")[0] for n in relevant}
                expected = {(issue+HOUR/2+idx*HOUR).strftime("%Y%m%d_%H%Mz") for idx in range(72)}
                evidence["hour_files_listed"] = len(observed & expected)
                for label, name in zip(("first_hour_mtime_utc", "last_hour_mtime_utc"), ends, strict=True):
                    if name in relevant:
                        _, head = cache.get(folder + name, 1000, method="HEAD")
                        raw_date = head["response_headers"]["Last-Modified"]
                        if raw_date:
                            evidence[label] = parsedate_to_datetime(raw_date).isoformat()
            except (ValueError, OSError) as exc:
                evidence["origin_index_error"] = str(exc)[:140]
            row.update(subset_status=status, content_hashes=json.dumps(hashes),
                       publication_evidence=json.dumps(evidence),
                       notes=f"No original publication receipt. {import_note}. {'; '.join(errors)}"[:600])
        except (ValueError, OSError, IndexError) as exc:
            row.update(subset_status="FAILED", notes=str(exc)[:400])
        audit.append(row)
    return audit, data


def other_forecast_audits():
    sources = [
        ("CAMS Global ADS", "https://ads.atmosphere.copernicus.eu/datasets/cams-global-atmospheric-composition-forecasts?tab=overview",
         "00/12 UTC +120 h; delayed archive and initial dissemination distinct. No dated issue-time receipt or authorised ADS account evidenced. No field requested."),
        ("IMD-FMI WRF-SILAM", "https://www.sciencedirect.com/science/article/abs/pii/S1352231026001068",
         "Published Chennai evaluation, winter 2020 case with 72 h forecasts. No dated machine-readable 2025 issue objects evidenced."),
        ("IMD WRF-HYSPLIT", "https://metnet.imd.gov.in/docs/imdnews/ANNUAL_REPORT2025English.pdf#page=76",
         "Forecast and analysis trajectory service. No dated site- and height-matched forecast arrays evidenced."),
        ("GEFS-Aerosols", "https://www.emc.ncep.noaa.gov/emc/pages/numerical_forecast_systems/gefs/documentation.php",
         "NOAA ensemble aerosol alternative. No pinned Tamil Nadu PM2.5 comparison contract or issue-vintage receipts established."),
        ("CAMS EAC4 and ERA5", "https://confluence.ecmwf.int/pages/viewpage.action?pageId=348791422",
         "Reanalyses cannot substitute for issued PM2.5 or valid-time forecast weather."),
    ]
    return [dict(source=source, issue_utc="", cycle_utc="", forecast_hours="", start_valid_utc="",
                 end_valid_exclusive_utc="", metadata_present=True, delivery_verified=False,
                 publication_evidence="", subset_status="CATALOGUE_ONLY", content_hashes="", url=url,
                 notes=note, metadata_sha256="", provider_object_etag="") for source, url, note in sources]


def assemble(scope, schedule, station_data, geos, weather):
    quality, manifest = [], []
    pairs = []
    weather_leads = scope["gfs"]["ledger_forecast_hours"]
    for station in scope["stations"]:
        sid = station["id"]
        rows, receipt = station_data[sid]
        bins, conflict_count = clock_bins(rows)
        _, _, grid_lat, grid_lon = native_cell(station["lat"], station["lon"])
        nonqualifying = 0
        possible = 0
        for issue, season in schedule.items():
            prior_hours, prior = diagnostic_summary(bins, issue-DAY, issue)
            for k, horizon in enumerate(scope["horizon_hours"]):
                end = issue + horizon*HOUR
                target_hours, target = diagnostic_summary(bins, end-DAY, end)
                if target is None:
                    nonqualifying += 1
                else:
                    possible += 1
                if horizon == 24 and target is not None and prior is not None:
                    pairs.append((sid, issue.isoformat(), prior, target))
                values = geos.get((issue, sid), [None]*72)[k*24:(k+1)*24]
                supported = sum(v is not None for v in values)
                weather_value = weather.get((issue, weather_leads[k]), {}).get(sid)
                upwind, cosine, travel = wind_pair(station, scope["stations"], weather_value) if weather_value else ("", None, None)
                manifest.append(dict(issue_utc=issue.isoformat(), season=season, station_openaq_id=sid,
                                     lead_hours=horizon, target_start_utc=(end-DAY).isoformat(), target_end_exclusive_utc=end.isoformat(),
                                     verified_target_pm25_ug_m3="", verified_target_mask=0,
                                     target_status="UPSTREAM_QA_INTERVAL_AND_TERMS_UNVERIFIED",
                                     station_archive_clock_bins=target_hours, station_archive_candidate_mean=target,
                                     verified_monitor_history_mask=0, monitor_history_status="HISTORICAL_PUBLICATION_UNVERIFIED",
                                     historical_station_prior_clock_bins=prior_hours, station_archive_prior_mean=prior,
                                     geos_archive_available_hours=supported, geos_archive_mean_pm25_rh35=np.mean(values).item() if supported == 24 else None,
                                     verified_ctm_mask=0, ctm_status="HISTORICAL_PUBLICATION_UNVERIFIED" if supported else "NO_DECODED_SUBSET",
                                     met_anchor_mask=int(weather_value is not None), met_anchor_issue_offset_h=weather_leads[k]-6,
                                     gfs_u_ms=weather_value["u"] if weather_value else None, gfs_v_ms=weather_value["v"] if weather_value else None,
                                     gfs_pblh_m=weather_value["pblh"] if weather_value else None,
                                     possible_upwind_station_id=upwind, upwind_alignment=cosine, upwind_travel_hours=travel,
                                     verified_upwind_observation_mask=0, grid_cell_lat=grid_lat, grid_cell_lon=grid_lon,
                                     station_provenance="station_object_receipts.json", forecast_provenance="AIRQ_ASTRA_V6_FORECAST_AVAILABILITY_AUDIT.csv"))
        source_times = sorted(row["time"] for row in rows)
        raw_units = sorted({row["raw_units"] for row in rows})
        quality.append(dict(openaq_id=sid, name=station["name"], jurisdiction="TNPCB via CPCB/OpenAQ",
                            lat=station["lat"], lon=station["lon"], stratum=station["role"], reporting_since=station["reporting_since"],
                            authority_site_id="", authority_site_id_status="SEE_METADATA_AUDIT",
                            expected_daily_archive_objects=receipt["expected"], decoded_daily_archive_objects=len(receipt["objects"]),
                            pm25_rows=len(rows), distinct_pm25_sensors=len({r["sensor"] for r in rows}), source_units="|".join(raw_units),
                            first_row_utc=source_times[0].isoformat() if source_times else "", last_row_utc=source_times[-1].isoformat() if source_times else "",
                            measurement_coordinate_pairs=json.dumps(sorted({(r["lat"],r["lon"]) for r in rows if r["lat"] is not None and r["lon"] is not None})),
                            utc_minute_counts=json.dumps(Counter(str(t.minute) for t in source_times)),
                            negative_value_rows=sum(r["value"] is not None and r["value"] < 0 for r in rows),
                            zero_value_rows=sum(r["value"] == 0 for r in rows),
                            non_numeric_value_rows=sum(r["value"] is None for r in rows), conflicting_sensor_timestamps=conflict_count,
                            candidate_timestamp_bin_windows=possible, other_scheduled_windows=nonqualifying, verified_target_windows=0,
                            upstream_flags_verified=False, original_measurement_publication_verified=False,
                            archive_columns="|".join(receipt["columns"]), licence="ATTRIBUTED_LOCAL_FEASIBILITY_REUSE_NOT_CLEARED_FOR_REDISTRIBUTION",
                            explorer=f"https://explore.openaq.org/locations/{sid}"))
    return manifest, quality, pairs


def attach_authority_evidence(quality):
    evidence = json.loads((OUT/"station_registry_evidence.json").read_text(encoding="utf-8"))
    for row in quality:
        entry = evidence["agency_rows"].get(str(row["openaq_id"]))
        if entry:
            if any(abs(entry[axis] - row[axis]) > .0001 for axis in ("lat", "lon")):
                raise ValueError("Authority registry coordinates differ")
            row["authority_site_id"] = entry["code"]
            row["authority_site_id_status"] = "NAME_OWNER_COORDINATES_MATCH_CPCB_SNAPSHOT"
        else:
            row["authority_site_id_status"] = "OPENAQ_CPCB_PROVIDER_TNPCB_OWNER_ONLY"
    return quality


def verify_manifest(scope, schedule, rows, forecasts):
    stations = {str(row["id"]) for row in scope["stations"]}
    expected = {(issue.isoformat(), station, str(lead)) for issue in schedule for station in stations
                for lead in scope["horizon_hours"]}
    actual = {(r["issue_utc"], r["station_openaq_id"], r["lead_hours"]) for r in rows}
    if len(rows)!=len(actual) or actual!=expected:
        raise ValueError("Repeated or missing station/issue/lead manifest rows")
    chemistry = {r["issue_utc"] for r in forecasts if r["source"]=="NOAA GEFS-Aerosols NODD"
                 and r["delivery_verified"]=="True" and r["subset_status"]=="VERIFIED_ORIGINAL_3H"}
    weather = {(r["issue_utc"], int(r["forecast_hours"])-6) for r in forecasts if r["source"]=="NOAA GFS NODD"
               and r["delivery_verified"]=="True" and r["subset_status"]=="VERIFIED_ORIGINAL"}
    for row in rows:
        issue, lead = utc(row["issue_utc"]), int(row["lead_hours"])
        end = issue + lead*HOUR
        if utc(row["target_end_exclusive_utc"]) != end or utc(row["target_start_utc"]) != end-DAY:
            raise ValueError("Incorrect target interval")
        if any(row[key]!="0" for key in ("verified_target_mask","verified_monitor_history_mask","verified_upwind_observation_mask")) or row["verified_target_pm25_ug_m3"]:
            raise ValueError("Unverified monitoring observations admitted")
        if int(row["verified_ctm_mask"])!=(row["issue_utc"] in chemistry) or int(row["gefs_pmtf_causal_mask"])!=int(row["verified_ctm_mask"]):
            raise ValueError("Chemistry mask does not match original-field delivery verification")
        if int(row["met_anchor_mask"])!=((row["issue_utc"],int(row["met_anchor_issue_offset_h"])) in weather):
            raise ValueError("Weather mask does not match original-field delivery verification")
    return dict(rows=len(rows), verified_label_rows=0,
                extracted_chemistry_rows=sum(int(r["verified_ctm_mask"]) for r in rows),
                extracted_weather_anchor_rows=sum(int(r["met_anchor_mask"]) for r in rows))


def run(mode):
    scope = json.loads(SCOPE.read_text(encoding="utf-8"))
    schedule = pilot_schedule(scope)
    if digest(SCOPE) != (OUT/"pilot_scope.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Scope changed after registration")
    cache = BoundedCache(OUT/"cache", scope["payload_limit_bytes"], scope["timeout_seconds"])
    start, cpu = perf_counter(), process_time()
    if mode == "verify":
        files = {kind:OUT/f"AIRQ_ASTRA_V6_{kind}.csv" for kind in (
            "PILOT_DATASET_MANIFEST","FORECAST_AVAILABILITY_AUDIT","STATION_QUALITY_AUDIT")}
        parsed = {}
        for key, path in files.items():
            with path.open(encoding="utf-8", newline="") as stream:
                parsed[key] = list(csv.DictReader(stream))
        summary = verify_manifest(scope,schedule,parsed["PILOT_DATASET_MANIFEST"],parsed["FORECAST_AVAILABILITY_AUDIT"])
        if {int(r["openaq_id"]) for r in parsed["STATION_QUALITY_AUDIT"]}!={s["id"] for s in scope["stations"]}:
            raise ValueError("Station audit roster differs from specification")
        hashes = {}
        for receipt_path in cache.root.glob("*.json"):
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            body_path = receipt_path.with_suffix(".body")
            if digest(body_path) != receipt["sha256"] or body_path.stat().st_size != receipt["bytes_received"]:
                raise ValueError("Cached provider artifact differs from its receipt")
            hashes[receipt_path.stem] = receipt["sha256"]
        verification = dict(summary, registered_scope_sha256=digest(SCOPE),
            sealed_csv_sha256={file.name:digest(file) for file in files.values()},
            cache_payload_hashes_verified=len(hashes), logged_payload_bytes=cache.received,
            cache_bytes=sum(p.stat().st_size for p in cache.root.iterdir() if p.is_file()),
            received_within_budget=cache.received <= scope["payload_limit_bytes"])
        if not verification["received_within_budget"]:
            raise ValueError("Logged payload exceeded registered budget")
        write_json(OUT/"pilot_integrity_verification.json", verification)
        print(verification)
        return
    if mode == "probe":
        issue = next(iter(schedule))
        cycle = issue-15*HOUR
        das, _ = cache.get(nccs_cycle(cycle)+".das", 16_000)
        off, _, _ = geos_metadata(das, cycle, issue)
        j, i, _, _ = native_cell(scope["stations"][0]["lat"], scope["stations"][0]["lon"])
        values, _ = geos_fetch(cache, nccs_cycle(cycle), off, j, i, scope["geo"]["max_point_payload_bytes"])
        print(f"Decoded verified-shape GEOS archival subset with {sum(v is not None for v in values)} nonmissing hours. Delivery unverified.")
        return
    if mode == "station":
        repair_station_outputs(cache, scope, schedule)
        return
    with ThreadPoolExecutor(max_workers=5) as workers:
        chemistry_parts = list(workers.map(lambda i: audit_geos(cache, scope, {i: schedule[i]}), schedule))
        weather_parts = list(workers.map(lambda i: audit_weather(cache, scope, {i: schedule[i]}), schedule))
        station_parts = list(workers.map(lambda s: probe_station(cache, s, schedule), scope["stations"]))
    forecasts = [row for rows, _ in chemistry_parts for row in rows]
    geos = {key: values for _, part in chemistry_parts for key, values in part.items()}
    weather_rows = [row for rows, _ in weather_parts for row in rows]
    weather = {key: values for _, part in weather_parts for key, values in part.items()}
    station_data = dict(zip((s["id"] for s in scope["stations"]), station_parts, strict=True))
    manifest, quality, pairs = assemble(scope, schedule, station_data, geos, weather)
    assert len(manifest) == 252
    write_csv(OUT/"AIRQ_ASTRA_V6_PILOT_DATASET_MANIFEST.csv", manifest)
    write_csv(OUT/"AIRQ_ASTRA_V6_STATION_QUALITY_AUDIT.csv", attach_authority_evidence(quality))
    write_csv(OUT/"AIRQ_ASTRA_V6_FORECAST_AVAILABILITY_AUDIT.csv", forecasts+weather_rows+other_forecast_audits())
    write_json(OUT/"station_object_receipts.json", {key: value[1] for key, value in station_data.items()})
    write_json(OUT/"pilot_measurements.json", {
        "wall_seconds_latest_execution": perf_counter()-start, "cpu_seconds_latest_execution": process_time()-cpu,
        "cache_hits_latest_execution": cache.cache_hits,
        "requests_by_class": dict(Counter(row["request_class"] for row in cache.attempts)),
        "requests_failed": sum(bool(row["error"]) for row in cache.attempts),
        "bytes_received": cache.received,
        "saved_cache_bytes": sum(file.stat().st_size for file in cache.root.iterdir() if file.is_file()),
        "complete_geos_issue_archives": sum(row["subset_status"]=="ARCHIVE_DIAGNOSTIC" for row in forecasts),
        "weather_slice_arrays": len(weather),
        "station_archive_persistence_pairs": len(pairs),
        "sha256": {file.name: digest(file) for file in OUT.glob("AIRQ_ASTRA_V6_*AUDIT.csv")} |
                  {"AIRQ_ASTRA_V6_PILOT_DATASET_MANIFEST.csv":digest(OUT/"AIRQ_ASTRA_V6_PILOT_DATASET_MANIFEST.csv")},
    })
    print(f"Manifest {len(manifest)} | archived GEOS issues {sum(r['subset_status']=='ARCHIVE_DIAGNOSTIC' for r in forecasts)}/14 | original GFS slices {len(weather)} | payload {cache.received} bytes")


def repair_station_outputs(cache, scope, schedule):
    """Reuse station downloads and regenerate only station columns in the existing pilot."""
    start, cpu = perf_counter(), process_time()
    before = cache.received
    with ThreadPoolExecutor(max_workers=5) as workers:
        station_parts = list(workers.map(lambda s: probe_station(cache, s, schedule), scope["stations"]))
    station_data = dict(zip((s["id"] for s in scope["stations"]), station_parts, strict=True))
    station_rows, quality, pairs = assemble(scope, schedule, station_data, {}, {})
    path = OUT/"AIRQ_ASTRA_V6_PILOT_DATASET_MANIFEST.csv"
    with path.open(encoding="utf-8", newline="") as source:
        combined = list(csv.DictReader(source))
    key_columns = ("issue_utc","station_openaq_id","lead_hours")
    to_merge = ("station_archive_clock_bins","station_archive_candidate_mean","historical_station_prior_clock_bins","station_archive_prior_mean")
    key = lambda row: tuple(str(row[col]) for col in key_columns)
    by_key = {key(row): row for row in station_rows}
    assert len(combined)==len(by_key)==252 and {key(row) for row in combined} == by_key.keys()
    for row in combined:
        row.update({col:by_key[key(row)][col] for col in to_merge})
    write_csv(path, combined)
    write_csv(OUT/"AIRQ_ASTRA_V6_STATION_QUALITY_AUDIT.csv", attach_authority_evidence(quality))
    write_json(OUT/"station_object_receipts.json", {station: data[1] for station, data in station_data.items()})
    write_json(OUT/"station_processing_measurements.json", {
        "wall_seconds":perf_counter()-start, "cpu_seconds":process_time()-cpu,
        "cache_hits":cache.cache_hits, "additional_payload_bytes":cache.received-before,
        "candidate_timestamp_bin_windows":sum(row["candidate_timestamp_bin_windows"] for row in quality),
        "candidate_persistence_pairs":len(pairs), "verified_targets":0,
    })
    print("Station objects", sum(row["decoded_daily_archive_objects"] for row in quality),
          "decoded PM2.5 rows", sum(row["pm25_rows"] for row in quality), "verified targets", 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("probe", "run", "station", "verify"))
    run(parser.parse_args().mode)
