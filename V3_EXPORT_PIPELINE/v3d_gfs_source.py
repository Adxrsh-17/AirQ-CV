"""Bounded regional GFS acquisition and original public object provenance."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from io import BytesIO
import re
from time import perf_counter, sleep
from urllib.parse import urlencode
import xml.etree.ElementTree as ET

import numpy as np
import requests
from rasterio.io import MemoryFile
from rasterio.windows import Window
from scipy.io import netcdf_file

from .contract import ROOT, digest, read_json, utc
from .v3a_dataset import atomic
from .v3c_predictability import OUT as V3C, save
from .v3c_source_screen import stream_metadata
from .v3c_weather_sample import VARS

CONFIG = ROOT / "V3D_EXPERIMENT_CONFIG.json"
OUT = ROOT / "experiments/V3D_ARCHIVED_WEATHER_20261126"
NODD = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/"
NCSS = "https://tds.gdex.ucar.edu/thredds/ncss/grid/files/g/d084001/"
RAIN = "Total_precipitation_surface_Mixed_intervals_Accumulation"
FIELDS = (*VARS, RAIN)


def cycle_at(issue, config):
    cycle = issue - timedelta(hours=config["cycle_hours_before_issue"])
    if issue.hour != 0 or cycle < utc(config["first_cycle"]) or issue.year >= 2024:
        raise ValueError("GFS issue is outside the permitted schedule")
    for lead in config["lead_hours"]:
        valid = cycle + timedelta(hours=lead)
        if not issue <= valid - timedelta(hours=config["precipitation_window_hours"]) < valid < issue + timedelta(days=5):
            raise ValueError("Weather sample falls outside the target interval")
    return cycle


def object_prefix(cycle):
    return f"gfs.{cycle:%Y%m%d}/{cycle:%H}/atmos/gfs.t{cycle:%H}z.pgrb2.0p25.f"


def source_objects(cycle, issue, config):
    prefix = object_prefix(cycle)
    url = NODD + "?" + urlencode({"list-type": 2, "prefix": prefix, "max-keys": 270})
    start = perf_counter()
    body = stream_metadata(url, 128_000)
    root = ET.fromstring(body)
    rows = {row.findtext("{*}Key"): row for row in root.findall("{*}Contents")}
    assets = {}
    for lead in config["lead_hours"]:
        key = f"{prefix}{lead:03d}"
        if key not in rows:
            continue
        node = rows[key]
        modified = utc(node.findtext("{*}LastModified"))
        etag = node.findtext("{*}ETag")
        assets[str(lead)] = dict(url=NODD+key, last_modified=modified.isoformat(), etag=etag,
                                length=int(node.findtext("{*}Size")),
                                verified=bool(re.fullmatch(r'"[0-9a-f]{32}"', etag or "")) and
                                cycle <= modified <= issue - timedelta(minutes=config["minimum_delivery_margin_minutes"]))
    return dict(url=url, bytes=len(body), seconds=perf_counter()-start, assets=assets)


def region():
    grid = read_json(ROOT/"V3A_DATASET_VERSION.json")["weather_grid"]
    dx, _, west, _, dy, north = grid["transform"]
    return dict(north=north, south=north+grid["height"]*dy, west=west, east=west+grid["width"]*dx)


def nc_path(cycle, lead):
    return OUT / "ncss" / f"{cycle:%Y%m%d%H}_{lead:03d}.nc"


def nc_url(cycle, lead):
    args = [("var", name) for name in FIELDS] + list(region().items()) + [
        ("vertCoord", 10), ("time", (cycle+timedelta(hours=lead)).isoformat().replace("+00:00","Z")),
        ("accept", "netcdf3")]
    return f"{NCSS}{cycle:%Y}/{cycle:%Y%m%d}/gfs.0p25.{cycle:%Y%m%d%H}.f{lead:03d}.grib2?" + urlencode(args)


def hour_coordinate(coord, cycle):
    unit, origin = coord.units.decode().split(" since ", 1)
    if unit.lower() not in ("hour", "hours") or utc(origin) != cycle:
        raise ValueError("Unrecognized time reference")
    return np.asarray(coord.data)


def decode(body, cycle, lead, rain_hours, include_rain=True):
    with netcdf_file(BytesIO(body), mmap=False) as f:
        variables = f.variables
        reference = next(v for v in variables.values() if getattr(v, "standard_name", b"")==b"forecast_reference_time")
        if not np.array_equal(hour_coordinate(reference, cycle).reshape(-1), [0]):
            raise ValueError("Unexpected forecast reference time")
        lat, lon = (np.array(variables[key][:], dtype=np.float64) for key in ("latitude", "longitude"))
        box = region()
        for coords, low, high in ((lat, box["south"], box["north"]), (lon, box["west"], box["east"])):
            if (coords.size < 2 or not np.allclose(np.abs(np.diff(coords)), .25) or
                    not np.allclose(np.mod(coords, .25), 0) or min(coords) > low+.25 or max(coords) < high-.25 or
                    min(coords) < low-.25 or max(coords) > high+.25):
                raise ValueError("Unexpected GFS quarter-degree footprint")
        maps = []
        for name in FIELDS if include_rain else VARS:
            v = variables[name]
            if (v.dimensions[-2:] != ("latitude", "longitude") or
                    v.data.size != lat.size*lon.size or not np.isfinite(v.data).all() or
                    getattr(v, "Grib2_Generating_Process_Type", b"") != b"Forecast"):
                raise ValueError(f"Invalid forecast field {name}")
            coord = variables[v.dimensions[0]]
            if name == RAIN:
                bounds = variables[coord.bounds.decode()]
                if (v.units != b"kg.m-2" or v.Grib2_Statistical_Process_Type != b"Accumulation" or
                        not np.array_equal(hour_coordinate(bounds, cycle), [[lead-rain_hours, lead]]) or
                        (v.data < 0).any()):
                    raise ValueError("Wrong precipitation units, values or six-hour bounds")
            elif (v.units != b"m/s" or not np.array_equal(hour_coordinate(coord, cycle), [lead]) or
                  not np.array_equal(variables[v.dimensions[1]].data, [10])):
                raise ValueError("Wrong wind units, height or valid time")
            maps.append(v.data.reshape(lat.size,lon.size).astype(np.float32))
        return lat, lon, np.stack(maps)


def extract_nodd(asset, lead, rain_hours, lat, lon):
    """Read three indexed GRIB messages for an independent source parity check."""
    index = stream_metadata(asset["url"]+".idx", 96_000)
    lines = [s.split(":") for s in index.decode().splitlines()]
    offsets = [int(row[1]) for row in lines] + [asset["length"]]
    labels = [("UGRD", "10 m above ground", f"{lead} hour fcst"),
              ("VGRD", "10 m above ground", f"{lead} hour fcst"),
              ("APCP", "surface", f"{lead-rain_hours}-{lead} hour acc fcst")]
    maps, payload = [], len(index)
    for label in labels:
        matches = [i for i,r in enumerate(lines) if tuple(r[3:6])==label]
        if len(matches)!=1:
            raise ValueError(f"Missing distinct index field {label}")
        i = matches[0]
        lo, hi = offsets[i], offsets[i+1]-1
        if not 0 < hi-lo < 8_000_000:
            raise ValueError("Unexpected original message size")
        with requests.get(asset["url"], headers={"Range": f"bytes={lo}-{hi}", "If-Match":asset["etag"]},
                          timeout=(10,20),stream=True) as response:
            if (response.status_code != 206 or response.headers.get("ETag") != asset["etag"] or
                    response.headers.get("Content-Range") != f"bytes {lo}-{hi}/{asset['length']}"):
                raise ValueError("Original range or ETag mismatch")
            body = response.content
        payload += len(body)
        with MemoryFile(body, ext=".grib2") as memory, memory.open() as ds:
            p0, q0 = ds.index(float(lon.min()),float(lat.max()))
            p1, q1 = ds.index(float(lon.max()),float(lat.min()))
            native_lon, native_lat = ds.xy(p0, q0)
            if (not np.allclose([native_lon,native_lat], [lon.min(),lat.max()]) or
                    not np.allclose(ds.res, [.25,.25]) or ds.count != 1):
                raise ValueError("Original message grid differs from subset grid")
            values = ds.read(1, window=Window(q0,p0,q1-q0+1,p1-p0+1))
            maps.append(values[::int(np.sign(lat[0]-lat[-1])),::int(np.sign(lon[-1]-lon[0]))])
    return np.stack(maps), payload


def retrieve(issue, config, *, parity=False, alternate=False):
    cycle = cycle_at(issue, config)
    path = OUT/"receipts"/f"{issue:%Y%m%d}.json"
    cached = {}
    previous_delivery = None
    if path.exists():
        receipt = read_json(path)
        if receipt["issue"] != issue.isoformat() or receipt["cycle"] != cycle.isoformat():
            raise ValueError("Cached forecast provenance differs from the request")
        cached = {field["lead"]:field for field in receipt["files"]}
        previous_delivery = receipt.get("delivery")
        for lead, field in cached.items():
            if digest(nc_path(cycle,lead)) != field["sha256"]:
                raise ValueError("Cached forecast payload changed")
        if receipt["status"]=="MEASURED" and (not parity or all("parity" in f for f in receipt["files"])):
            return receipt
    receipt = dict(issue=issue.isoformat(), cycle=cycle.isoformat(), status="INCOMPLETE", files=[])
    start = perf_counter()
    try:
        source = previous_delivery or source_objects(cycle,issue,config)
        receipt["delivery"] = source
        for lead in config["lead_hours"]:
            asset = source["assets"].get(str(lead))
            url, local = nc_url(cycle,lead), nc_path(cycle,lead)
            if alternate:
                url = url.replace("tds.gdex.ucar.edu","thredds.rda.ucar.edu")
            if lead in cached and (not parity or "parity" in cached[lead]):
                receipt["files"].append(cached[lead])
                continue
            seconds = perf_counter()
            attempts = []
            if lead in cached:
                body = local.read_bytes()
            else:
                trials = 1 if alternate else 3
                for trial in range(trials):
                    try:
                        body = stream_metadata(url,128_000)
                        break
                    except requests.RequestException as exc:
                        response = getattr(exc,"response",None)
                        attempts.append(response.status_code if response is not None else type(exc).__name__)
                        if trial+1 == trials or attempts[-1] in (400,403,404):
                            raise
                        sleep(2+trial)
            lat, lon, values = decode(body,cycle,lead,config["precipitation_window_hours"])
            local.parent.mkdir(parents=True,exist_ok=True)
            temp = local.with_suffix(".tmp")
            temp.write_bytes(body)
            temp.replace(local)
            field = dict(lead=lead, url=url, bytes=len(body), sha256=digest(local),
                         seconds=perf_counter()-seconds, retries=attempts, shape=list(values.shape))
            receipt["files"].append(field)
            if parity:
                if not asset or not asset["verified"]:
                    raise ValueError("Pilot original object timestamp or identity is unverified")
                exact, size = extract_nodd(asset,lead,config["precipitation_window_hours"],lat,lon)
                delta = np.max(np.abs(exact-values),axis=(1,2)).tolist()
                field["parity"] = dict(bytes=size,max_abs_delta=delta,checked_points=int(lat.size*lon.size))
                if not np.allclose(exact,values,atol=1e-5,rtol=1e-6):
                    raise ValueError("NOAA source and subset values differ")
        receipt["status"] = "MEASURED"
    except (requests.RequestException, ET.ParseError, StopIteration, KeyError, OSError, ValueError) as exc:
        receipt["error"] = str(exc)[:280]
        receipt["error_type"] = type(exc).__name__
    receipt["seconds"] = perf_counter()-start
    save(path,receipt)
    return receipt


def logged_delivery(row, config):
    return row["status"]=="MEASURED" and all(row["delivery"]["assets"].get(str(lead),{}).get("verified",False)
                                               for lead in config["lead_hours"])


def run(stage, workers=None):
    config = read_json(CONFIG)
    plan = read_json(OUT/"schedule.json")
    if plan["config_sha256"] != digest(CONFIG) or any(config[k] for k in ("development_2024_access","final_access","neural_training")):
        raise ValueError("Weather configuration or scope changed")
    issues = [utc(r) for r in plan["issues"]]
    start = perf_counter()
    if stage == "pilot":
        dates = [min(d for d in issues if (d.year,d.month,d.day)>=(year,8,20)) for year in (2021,2022,2023)]
        rows = [retrieve(d,config,parity=True) for d in dates]
        profile = read_json(V3C/"gfs_regional_profile.json")
        # Check the predecessor transport receipts and grid with the same parser.
        prior = []
        for row in profile["results"]:
            name = row["cycle"]
            source = V3C/f"gfs_wind_{name}.nc"
            if row["status"]=="MEASURED" and digest(source)==row["sha256"]:
                cycle = utc(f"{name[:4]}-{name[4:6]}-{name[6:8]}T{name[8:]}:00:00Z")
                lat,lon,_ = decode(source.read_bytes(),cycle,24,6,include_rain=False)
                prior.append(dict(cycle=name,points=int(lat.size*lon.size),sha256=digest(source)))
        save(OUT/"pilot.json",dict(status="PASSED" if all(logged_delivery(r,config) for r in rows) else "FAILED",
                                   rows=rows,reused_v3c_controls=prior,seconds=perf_counter()-start))
        print([(r["issue"],r["status"],r.get("error")) for r in rows],flush=True)
        return
    if read_json(OUT/"pilot.json")["status"] != "PASSED":
        raise ValueError("Bounded source parity gate has not passed")
    workers = workers or config["request_workers"]
    if stage=="repair":
        path = OUT/"acquisition.json"
        original = read_json(path)
        initial = OUT/"acquisition_initial.json"
        if original.get("repair_seconds") is not None:
            return
        if initial.exists() and digest(initial)!=digest(path):
            raise ValueError("Initial acquisition ledger changed")
        if not initial.exists():
            atomic(initial,path.read_text(encoding="utf-8"))
        incomplete = [utc(row["issue"]) for row in original["rows"] if row["status"]!="MEASURED"]
        with ThreadPoolExecutor(workers) as pool:
            repaired = {row["issue"]:row for row in pool.map(lambda date: retrieve(date,config,alternate=True), incomplete)}
        rows = [repaired.get(row["issue"],row) for row in original["rows"]]
        save(path,dict(**{k:v for k,v in original.items() if k!="rows"},rows=rows,repair_endpoint="thredds.rda.ucar.edu",
                         repair_attempted=len(incomplete),repair_seconds=perf_counter()-start,
                         repair_recovered=sum(r["status"]=="MEASURED" for r in repaired.values())))
        print(f"Complete regional issues after repair {sum(r['status']=='MEASURED' for r in rows)}/{len(rows)}",flush=True)
        return
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(lambda issue: retrieve(issue,config),issues))
    save(OUT/"acquisition.json",dict(config_sha256=digest(CONFIG),schedule_sha256=digest(OUT/"schedule.json"),
                                     pilot_sha256=digest(OUT/"pilot.json"),rows=rows,
                                     workers=workers,seconds=perf_counter()-start))
    print(f"Complete regional issues {sum(r['status']=='MEASURED' for r in rows)}/{len(rows)}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("pilot","acquire","repair"))
    parser.add_argument("--workers",type=int,choices=range(1,9))
    args = parser.parse_args()
    run(args.stage,args.workers)
