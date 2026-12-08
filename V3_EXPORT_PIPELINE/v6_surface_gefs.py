"""Audit genuine NODD GEFS-Aerosols cycles for the same V6 development panel."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import timedelta
import json
import math
from time import perf_counter, process_time

import numpy as np
from rasterio.io import MemoryFile

from .contract import digest, utc
from .v6_surface_pilot import OUT, SCOPE, pilot_schedule, write_csv, write_json
from .v6_surface_sources import BoundedCache, HOUR, s3_listing


FALLBACK_SCOPE = OUT / "gefs_fallback_scope.json"


def total_pmtf_range(body, cycle, lead, size):
    rows = [row.split(":") for row in body.decode("ascii").splitlines() if row.strip()]
    offsets = [int(row[1]) for row in rows] + [size]
    if len(offsets) == 1 or sorted(set(offsets)) != offsets:
        raise ValueError("Invalid GEFS index")
    period = {f"{lead} hour fcst"}
    if lead % 24 == 0:
        period.add(f"{lead//24} day fcst")
    hits = [index for index, row in enumerate(rows)
            if len(row) >= 8 and row[2:5] == [f"d={cycle:%Y%m%d%H}", "PMTF", "surface"]
            and row[5] in period and row[6:8] == ["aerosol=Total aerosol", "aerosol_size <2.5e-06"]]
    if len(hits) != 1:
        raise ValueError("No unique surface total-aerosol PMTF 2.5 µm GRIB message")
    i, = hits
    return offsets[i], offsets[i+1] - 1


def decode_sample(body, stations, cycle, lead):
    with MemoryFile(body, ext=".grib2") as mem, mem.open() as field:
        tags = field.tags(1)
        valid = cycle + lead*HOUR
        if (field.count != 1 or not np.allclose(field.res, [.25, .25]) or
                int(tags["GRIB_REF_TIME"].split()[0]) != int(cycle.timestamp()) or
                int(tags["GRIB_VALID_TIME"].split()[0]) != int(valid.timestamp())):
            raise ValueError("GEFS field did not align to the 0.25° issued grid and valid time")
        unit = tags["GRIB_UNIT"].strip("[]").replace("μ", "µ")
        if unit not in {"10^-6g/m^3", "µg/m^3", "ug/m^3", "ug m-3", "µg m-3"}:
            raise ValueError(f"GEFS decoder supplied an unverified unit {unit!r}")
        result = {}
        for station, data in zip(stations, field.sample([(s["lon"], s["lat"]) for s in stations]), strict=True):
            value = float(data[0])
            if not math.isfinite(value) or not 0 <= value < 1e6:
                raise ValueError("Nonphysical or missing GEFS PMTF sample")
            result[station["id"]] = value
        return result, unit


def eligible_assets(cache, fallback, issue):
    cycle = issue - (24-fallback["cycle_utc_hour"])*HOUR
    base = fallback["archive"]
    prefix = f"gefs.{cycle:%Y%m%d}/{cycle:%H}/chem/pgrb2ap25/gefs.chem.t{cycle:%H}z.a2d_0p25.f"
    listed, receipt = s3_listing(cache, base, prefix, 90)
    leads = list(range(fallback["required_start_lead_hours"], fallback["required_end_lead_hours"]+1,
                       fallback["sample_spacing_hours"]))
    files = {}
    for lead in leads:
        key = f"{prefix}{lead:03d}.grib2"
        obj = listed.get(key)
        if obj and key+".idx" in listed:
            if not cycle <= obj["last_modified"] <= issue-timedelta(minutes=fallback["min_delivery_margin_minutes"]):
                continue
            idx = listed[key+".idx"]
            if idx["last_modified"] > issue-timedelta(minutes=fallback["min_delivery_margin_minutes"]):
                continue
            files[lead] = dict(obj, url=base+key, index_etag=idx["etag"])
    return cycle, leads, files, receipt


def assay_issue(cache, scope, fallback, issue, probe=False):
    sampled = issue.date().isoformat() in fallback["sample_issue_days"]
    cycle = issue-(24-fallback["cycle_utc_hour"])*HOUR
    row = dict(source="NOAA GEFS-Aerosols NODD", issue_utc=issue.isoformat(), cycle_utc=cycle.isoformat(),
               forecast_hours=78, start_valid_utc=issue.isoformat(), end_valid_exclusive_utc=(issue+72*HOUR).isoformat(),
               metadata_present=False, delivery_verified=False, publication_evidence="",
               subset_status="NOT_SAMPLED", content_hashes="", url=fallback["archive"],
               notes="", metadata_sha256="", provider_object_etag="")
    result, evidence = {}, {}
    try:
        cycle, required, assets, receipt = eligible_assets(cache, fallback, issue)
        row.update(metadata_present=bool(assets), delivery_verified=len(assets)==len(required),
                   metadata_sha256=receipt["sha256"], url=receipt["url"],
                   publication_evidence=json.dumps({
                       "eligible_original_leads":len(assets), "expected_original_leads":len(required),
                       "latest_original_object_mtime_utc":max((a["last_modified"].isoformat() for a in assets.values()), default="")
                   }), notes="Inventory uses historical NOAA public object timestamps and companion indexes.")
        if sampled and len(assets) == len(required):
            for lead in required[:1] if probe else required:
                asset = assets[lead]
                idx, identity = cache.get(asset["url"]+".idx", 15_000, headers={"If-Match":asset["index_etag"]})
                if identity["response_headers"]["ETag"] != asset["index_etag"]:
                    raise ValueError("GEFS index ETag differed from its original-object listing")
                low, high = total_pmtf_range(idx, cycle, lead, asset["size"])
                size = high-low+1
                if not 0 < size <= 3_000_000:
                    raise ValueError("GEFS selected message exceeds the range cap")
                body, original = cache.get(asset["url"], size,
                    headers={"If-Match":asset["etag"],"Range":f"bytes={low}-{high}"},
                    expected_range=f"bytes {low}-{high}/{asset['size']}", request_class="chemistry_grib_message")
                points, unit = decode_sample(body, scope["stations"], cycle, lead)
                result[lead] = points
                evidence[lead] = {"index_sha256": identity["sha256"], "grib_sha256": original["sha256"],
                                  "unit":unit, "native_valid_utc": (cycle + lead*HOUR).isoformat()}
            row.update(subset_status="VERIFIED_ORIGINAL_3H" if len(result) == len(required) else "PROBE",
                       content_hashes=json.dumps(evidence))
    except (ValueError, OSError, KeyError) as exc:
        row.update(subset_status="FAILED_PARTIAL" if result else "FAILED", content_hashes=json.dumps(evidence),
                   notes=f"{row['notes']} {str(exc)[:340]}".strip())
    means = {}
    if row["subset_status"] == "VERIFIED_ORIGINAL_3H":
        for station in scope["stations"]:
            sid = station["id"]
            for step, horizon in enumerate(scope["horizon_hours"]):
                window = [result[lead][sid] for lead in range(6+24*step, 6+horizon+1, 3)]
                means[sid,horizon] = interval_mean(window)
    return row, means


def interval_mean(values):
    if len(values) != 9 or any(v is None or not math.isfinite(v) for v in values):
        raise ValueError("A three-hour instantaneous quadrature needs all nine hourly boundary nodes")
    return (sum(values[1:-1]) + (values[0]+values[-1])/2)/8


def run(probe=False):
    scope = json.loads(SCOPE.read_text(encoding="utf-8"))
    fallback = json.loads(FALLBACK_SCOPE.read_text(encoding="utf-8"))
    for path in (SCOPE, FALLBACK_SCOPE):
        if digest(path) != path.with_suffix(".sha256").read_text(encoding="ascii").strip():
            raise ValueError("Scope changed after registration")
    if ([fallback[k] for k in ("cycle_utc_hour","required_start_lead_hours","required_end_lead_hours","sample_spacing_hours")] != [18,6,78,3] or
        fallback["sample_issue_days"] != scope["gfs"]["sample_issue_days"] or
        fallback["archive"] != "https://noaa-gefs-pds.s3.amazonaws.com/"):
        raise ValueError("Fallback altered the pilot schedule or physical forecast protocol")
    schedule = pilot_schedule(scope)
    cache = BoundedCache(OUT/"cache", scope["payload_limit_bytes"], scope["timeout_seconds"])
    measured, cpu = perf_counter(), process_time()
    prior_payload = cache.received
    if probe:
        row, _ = assay_issue(cache, scope, fallback, next(iter(schedule)), probe=True)
        print(row["subset_status"], row["notes"], row["content_hashes"])
        return
    with ThreadPoolExecutor(4) as workers:
        parts = list(workers.map(lambda issue: assay_issue(cache, scope, fallback, issue), schedule))
    by_issue = {row["issue_utc"]:means for row, means in parts}
    manifest_path = OUT/"AIRQ_ASTRA_V6_PILOT_DATASET_MANIFEST.csv"
    audit_path = OUT/"AIRQ_ASTRA_V6_FORECAST_AVAILABILITY_AUDIT.csv"
    with manifest_path.open(encoding="utf-8", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    with audit_path.open(encoding="utf-8", newline="") as stream:
        audits = [r for r in csv.DictReader(stream) if r["source"] not in {"GEFS-Aerosols","NOAA GEFS-Aerosols NODD"}]
    for row in manifest:
        value = by_issue[row["issue_utc"]].get((int(row["station_openaq_id"]), int(row["lead_hours"])))
        row["gefs_pmtf_trapezoid_mean_ug_m3"] = value
        row["gefs_pmtf_causal_mask"] = int(value is not None)
        row["verified_ctm_mask"] = int(value is not None)
        row["ctm_status"] = "GEFS_PMTF_3H_QUADRATURE" if value is not None else row["ctm_status"]
    write_csv(manifest_path, manifest)
    write_csv(audit_path, audits+[row for row,_ in parts])
    write_json(OUT/"gefs_fallback_measurements.json", {
        "verified_complete_original_issue_inventories":sum(bool(row["delivery_verified"]) for row,_ in parts),
        "verified_decoded_cycles":sum(row["subset_status"]=="VERIFIED_ORIGINAL_3H" for row,_ in parts),
        "causal_chemistry_station_issue_lead_rows":sum(int(row["gefs_pmtf_causal_mask"]) for row in manifest),
        "additional_payload_bytes_this_invocation":cache.received - prior_payload,
        "all_logged_payload_bytes":cache.received, "wall_seconds":perf_counter()-measured,
        "cpu_seconds":process_time()-cpu, "cache_hits_this_invocation":cache.cache_hits,
        "artifact_hashes":{path.name:digest(path) for path in (manifest_path,audit_path)}
    })
    print("GEFS-Aerosols inventories", sum(bool(r["delivery_verified"]) for r,_ in parts),
          "decoded cycles", sum(bool(m) for _,m in parts), "all payload bytes", cache.received)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true")
    run(parser.parse_args().probe)
