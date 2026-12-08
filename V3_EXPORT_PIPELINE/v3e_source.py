"""Acquire and validate the minimum GFS fields for the SO2 process screen."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Lock
from time import perf_counter, sleep
from urllib.parse import urlencode

import numpy as np
import requests
from rasterio.io import MemoryFile
from rasterio.windows import Window
from scipy.io import netcdf_file

from .contract import ROOT, digest, read_json, utc
from .v3a_dataset import atomic
from .v3a_residual import verify_seals
from .v3c_predictability import save as write_json
from .v3c_source_screen import stream_metadata
from . import v3d_gfs_source as d

CONFIG = ROOT / "V3E_EXPERIMENT_CONFIG.json"
OUT = ROOT / "experiments/V3E_SO2_ATMOSPHERIC_20261126"
HPBL = "Planetary_Boundary_Layer_Height_surface"
U850 = "u-component_of_wind_isobaric"
V850 = "v-component_of_wind_isobaric"
PRESSURE = "Pressure_surface"
MID_FIELDS = (HPBL, U850, V850, PRESSURE)
MID = 72


def save(path, data):
    for attempt in range(5):
        try:
            return write_json(path,data)
        except PermissionError:
            if attempt==4:
                raise
            sleep(.2*(attempt+1))


def preflight():
    config, previous = read_json(CONFIG), read_json(d.CONFIG)
    if (any(config[k] for k in ("development_2024_access","final_access","neural_training")) or
            (config["product"],config["horizon_days"],config["leads_hours"],config["folds"]) !=
            ("SO2",5,[12,72,132],["fold_2022","fold_2023"])):
        raise ValueError("Experiment scope is outside the locked V3E specification")
    registry = read_json(ROOT/"V3A_EXPERIMENT_REGISTRY.json")["v3d_weather"]
    old_plan = read_json(d.OUT/"schedule.json")
    protected = {ROOT/p:h for p,h in old_plan["seals"].items()}
    receipt = read_json(d.OUT/"run_receipt.json")
    protected.update({d.CONFIG:registry["config_sha256"], d.OUT/"acquisition.json":registry["acquisition_sha256"],
        ROOT/"V3D_EXPERIMENT_RESULTS.csv":registry["results_sha256"],
        d.OUT/"metrics.csv":receipt["results_sha256"],d.OUT/"co_support_receipt.json":registry["co_support_receipt_sha256"]})
    for p in (d.OUT/"diagnostics.json", d.OUT/"schedule.json", ROOT/"V3D_WEATHER_ANALYSIS.md", ROOT/"V3D_RESEARCH_DECISION.md"):
        protected[p] = digest(p)
    verify_seals(protected)
    rows = [r for r in read_json(d.OUT/"acquisition.json")["rows"] if d.logged_delivery(r,previous)]
    if len(rows)>config["budget"]["max_cycles"] or len(rows)!=registry["original_delivery_evidenced_issues"]:
        raise ValueError("Weather scope differs from the source and request budget")
    for row in rows:
        if d.cycle_at(utc(row["issue"]),previous)!=utc(row["cycle"]):
            raise ValueError("Predecessor cycle fails chronology verification")
    seal = dict(config_sha256=digest(CONFIG),issues=[r["issue"] for r in rows],
                inputs={str(p.relative_to(ROOT)):h for p,h in protected.items()})
    path = OUT/"plan.json"
    if path.exists() and read_json(path)!=seal:
        raise ValueError("Sealed V3E source plan changed")
    if not path.exists():
        save(path,seal)
        atomic(OUT/CONFIG.name,CONFIG.read_text(encoding="utf-8"))
    return config, previous, rows, seal


def fields_url(cycle, lead, alternate=False):
    host = d.NCSS.replace("tds.gdex.ucar.edu","thredds.rda.ucar.edu") if alternate else d.NCSS
    base = f"{host}{cycle:%Y}/{cycle:%Y%m%d}/gfs.0p25.{cycle:%Y%m%d%H}.f{lead:03d}.grib2"
    fields = (d.RAIN,*MID_FIELDS) if lead==MID else (d.RAIN,)
    args = [("var",v) for v in fields] + list(d.region().items()) + [("time","all"),("accept","netcdf3")]
    if lead==MID:
        args.append(("vertCoord",85000))
    return base+"?"+urlencode(args)


def decode_fields(body, cycle, lead):
    with netcdf_file(BytesIO(body),mmap=False) as f:
        variables = f.variables
        ref = next(v for v in variables.values() if getattr(v,"standard_name",b"")==b"forecast_reference_time")
        if not np.array_equal(d.hour_coordinate(ref,cycle).reshape(-1),[0]):
            raise ValueError("Unexpected forecast initialization")
        lat,lon = (np.array(variables[name].data,dtype=np.float64) for name in ("latitude","longitude"))
        for coord in (lat,lon):
            if coord.size<2 or not np.allclose(abs(np.diff(coord)),.25) or not np.allclose(coord*4,np.round(coord*4)):
                raise ValueError("Unexpected quarter-degree forecast grid")
        for name,cell in (("latitude",b"degrees_north"),("longitude",b"degrees_east")):
            if variables[name].units!=cell:
                raise ValueError("Unexpected geographic units")
        rain = variables[d.RAIN]
        time = variables[rain.dimensions[0]]
        bounds = d.hour_coordinate(variables[time.bounds.decode()],cycle)
        index = np.flatnonzero(np.all(bounds==[0,lead],axis=1))
        if (len(index)!=1 or rain.units!=b"kg.m-2" or rain.Grib2_Statistical_Process_Type!=b"Accumulation" or
                rain.Grib2_Generating_Process_Type!=b"Forecast" or rain.dimensions[-2:]!=("latitude","longitude")):
            raise ValueError("Whole-cycle precipitation bounds or units are unverified")
        output = [rain.data[index[0]].astype(np.float32)]
        if lead==MID:
            for name,units,lo,hi in ((HPBL,b"m",0,10000), (U850,b"m/s",-150,150),
                                      (V850,b"m/s",-150,150), (PRESSURE,b"Pa",40000,115000)):
                field = variables[name]
                if (field.units!=units or field.dimensions[-2:]!=("latitude","longitude") or
                        field.Grib2_Generating_Process_Type!=b"Forecast" or
                        not np.array_equal(d.hour_coordinate(variables[field.dimensions[0]],cycle),[lead]) or
                        not np.all((field.data>=lo)&(field.data<=hi))):
                    raise ValueError(f"Unexpected field type, time or values for {name}")
                if name in (U850,V850):
                    level = variables[field.dimensions[1]]
                    if level.units!=b"Pa" or not np.array_equal(level.data,[85000]):
                        raise ValueError("Expected 850 hPa winds")
                output.append(field.data.reshape(lat.size,lon.size).astype(np.float32))
        if not np.isfinite(output[0]).all() or (output[0]<0).any():
            raise ValueError("Invalid accumulated rain")
        return lat,lon,np.stack(output)


def cache_path(cycle,lead):
    return OUT/"ncss"/f"{cycle:%Y%m%d%H}_{lead:03d}.nc"


def crop(lat,lon,maps,grid):
    dx,_,west,_,dy,north = grid["transform"]
    if (grid["crs"],dx,dy)!=("EPSG:4326",.25,-.25):
        raise ValueError("Unexpected V3D grid")
    x = west+(np.arange(grid["width"])+.5)*dx
    y = north+(np.arange(grid["height"])+.5)*dy
    row = np.argmin(abs(lat[:,None]-y),axis=0)
    col = np.argmin(abs(lon[:,None]-x),axis=0)
    if not np.allclose(lat[row],y) or not np.allclose(lon[col],x):
        raise ValueError("Forecast coordinates differ from V3D centers")
    return maps[:,row][:,:,col]


def original_parity(asset, cycle, lead, lat, lon, expected, budget, reserve=lambda size: None, *, rain_only=False):
    reserve(96_000)
    index = stream_metadata(asset["url"]+".idx",96_000)
    if len(index)>budget:
        raise ValueError("Original-message probe budget reached")
    rows = [line.split(":") for line in index.decode().splitlines()]
    offsets = [int(r[1]) for r in rows]+[asset["length"]]
    period = f"{lead} hour" if lead%24 else f"{lead//24} day"
    label = ("APCP","surface",f"0-{period} acc fcst")
    wind_period = f"{lead} hour fcst"
    labels = [label]+([("HPBL","surface",wind_period),("UGRD","850 mb",wind_period),
                      ("VGRD","850 mb",wind_period),("PRES","surface",wind_period)] if lead==MID and not rain_only else [])
    received = len(index)
    errors, fields = [], []
    targets = [None]*len(labels) if expected is None else expected
    for key,target in zip(labels,targets,strict=True):
        allowed = [key]
        if key==label and lead==MID:
            allowed.append(("APCP","surface",f"0-{lead} hour acc fcst"))
        matches = [i for i,row in enumerate(rows) if row[2]==f"d={cycle:%Y%m%d%H}" and tuple(row[3:6]) in allowed]
        if len(matches)!=1:
            raise ValueError(f"Missing exact original GRIB message {key} ({period})")
        i = matches[0]
        lo,hi = offsets[i],offsets[i+1]-1
        size = hi-lo+1
        if not 0<size<=min(8_000_000,budget-received):
            raise ValueError("Original-message probe budget reached")
        reserve(size)
        with requests.get(asset["url"],headers={"Range":f"bytes={lo}-{hi}","If-Match":asset["etag"]},
                          timeout=(10,20),stream=True) as response:
            if (response.status_code!=206 or response.headers.get("ETag")!=asset["etag"] or
                    response.headers.get("Content-Range")!=f"bytes {lo}-{hi}/{asset['length']}"):
                raise ValueError("Original NOAA message identity or byte range differs")
            body = response.content
        if len(body)!=size:
            raise ValueError("Truncated original NOAA message")
        received += size
        with MemoryFile(body,ext=".grib2") as memory, memory.open() as ds:
            r0,c0 = ds.index(float(lon.min()),float(lat.max()))
            r1,c1 = ds.index(float(lon.max()),float(lat.min()))
            if ds.count!=1 or not np.allclose(ds.res,[.25,.25]) or not np.allclose(ds.xy(r0,c0),[lon.min(),lat.max()]):
                raise ValueError("NOAA original grid differs")
            raw = ds.read(1,window=Window(c0,r0,c1-c0+1,r1-r0+1))
        aligned = raw[::int(np.sign(lat[0]-lat[-1])),::int(np.sign(lon[-1]-lon[0]))]
        fields.append(aligned)
        if not np.isfinite(aligned).all() or (key==label and (aligned<0).any()):
            raise ValueError(f"Original NOAA values are invalid for {key}")
        if target is not None:
            errors.append(float(np.max(np.abs(aligned-target))))
            if not np.allclose(aligned,target,atol=1e-5,rtol=1e-6):
                raise ValueError(f"Original NOAA values differ for {key}")
    return dict(bytes=received,max_abs_differences=errors,points_per_field=int(lat.size*lon.size),
                mode="direct_original" if expected is None else "mirror_parity"),np.stack(fields)


def read_cached(cycle,lead,record):
    local = cache_path(cycle,lead)
    if record.get("encoding")=="rain_npz":
        local = OUT/"rain_nodd"/local.with_suffix(".npz").name
    elif record.get("encoding")=="npz":
        local = local.with_suffix(".npz")
    if digest(local)!=record["sha256"]:
        raise ValueError("Forecast cache checksum changed")
    if record.get("encoding") in ("npz","rain_npz"):
        with np.load(local,allow_pickle=False) as state:
            return state["latitude"],state["longitude"],state["values"]
    return decode_fields(local.read_bytes(),cycle,lead)


def store_original(local,asset,lat,lon,values):
    path = local.with_suffix(".npz")
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as file:
        np.savez(file,latitude=lat,longitude=lon,values=values)
    temporary.replace(path)
    return dict(sha256=digest(path),bytes=path.stat().st_size,url=asset["url"],encoding="npz")


def original_grid(source):
    prior = next(f for f in source["files"] if f["lead"]==72)
    cycle = utc(source["cycle"])
    native = d.nc_path(cycle,72)
    if digest(native)!=prior["sha256"]:
        raise ValueError("V3D midpoint reference geometry differs")
    return d.decode(native.read_bytes(),cycle,72,6)[:2]


def transfer(source, config, previous, *, parity_budget=0, preferred_indexed=None):
    issue,cycle = map(utc,(source["issue"],source["cycle"]))
    p = OUT/"receipts"/f"{issue:%Y%m%d}.json"
    receipt = read_json(p) if p.exists() else dict(issue=source["issue"],cycle=source["cycle"],fields={},attempts=[])
    if (receipt["issue"],receipt["cycle"])!=(source["issue"],source["cycle"]):
        raise ValueError("Cached scope differs")
    if receipt.get("status") in ("COMPLETE","DELIVERY_UNVERIFIED") and (not parity_budget or "parity" in receipt):
        for key,rec in receipt["fields"].items():
            local = cache_path(cycle,int(key))
            if rec.get("encoding")=="npz":
                local = local.with_suffix(".npz")
            if digest(local)!=rec["sha256"]:
                raise ValueError("Cached forecast differs from receipt")
        return receipt
    timer = perf_counter()
    try:
        proof = dict(previous,lead_hours=config["leads_hours"])
        delivery = receipt.get("delivery") or d.source_objects(cycle,issue,proof)
        receipt["delivery"] = delivery
        assets = delivery["assets"]
        if not all(assets.get(str(h),{}).get("verified") for h in config["leads_hours"]):
            receipt["status"] = "DELIVERY_UNVERIFIED"
            return receipt
        if assets[str(MID)]!=source["delivery"]["assets"][str(MID)]:
            raise ValueError("Midpoint NOAA object differs from frozen V3D identity")
        parity = dict(receipt.get("parity",{}))
        grid = read_json(ROOT/"V3A_DATASET_VERSION.json")["weather_grid"]
        for lead in config["leads_hours"]:
            key, local = str(lead),cache_path(cycle,lead)
            saved = receipt["fields"].get(key)
            if (not saved and preferred_indexed and lead==preferred_indexed.lead and
                    key not in receipt.get("direct_primary",{})):
                report = receipt.setdefault("direct_primary",{})
                try:
                    lat,lon = original_grid(source)
                    proof,values = original_parity(assets[key],cycle,lead,lat,lon,None,8_000_000,preferred_indexed.reserve)
                    crop(lat,lon,values,grid)
                    saved = receipt["fields"][key] = store_original(local,assets[key],lat,lon,values)
                    report[key] = dict(status="COMPLETE",**proof)
                except (OSError,ValueError,requests.RequestException) as exc:
                    report[key] = dict(status="INCOMPLETE",error=f"{type(exc).__name__}: {str(exc)[:150]}")
                save(p,receipt)
            if saved:
                lat,lon,values = read_cached(cycle,lead,saved)
            else:
                attempts = [a for a in receipt["attempts"] if a["lead"]==lead]
                for alternate in (False,True)[len(attempts):]:
                    url = fields_url(cycle,lead,alternate)
                    attempt = dict(lead=lead,url=url)
                    try:
                        body = stream_metadata(url,config["budget"]["max_regional_bytes_each"])
                        lat,lon,values = decode_fields(body,cycle,lead)
                        crop(lat,lon,values,grid)
                        local.parent.mkdir(parents=True,exist_ok=True)
                        temporary = local.with_suffix(".tmp")
                        temporary.write_bytes(body)
                        temporary.replace(local)
                        receipt["fields"][key] = dict(sha256=digest(local),bytes=len(body),url=url)
                        attempt["status"] = "COMPLETE"
                    except (requests.RequestException,OSError,ValueError,KeyError,StopIteration) as exc:
                        response = getattr(exc,"response",None)
                        attempt["status"] = response.status_code if response is not None else type(exc).__name__
                        attempt["detail"] = str(exc).split(" for url:")[0][:160]
                    receipt["attempts"].append(attempt)
                    save(p,receipt)
                    if key in receipt["fields"]:
                        break
                if key not in receipt["fields"]:
                    if not parity_budget:
                        continue
                    lat,lon = original_grid(source)
                    proof,values = original_parity(assets[key],cycle,lead,lat,lon,None,
                                                   parity_budget-sum(r["bytes"] for r in parity.values()))
                    crop(lat,lon,values,grid)
                    receipt["fields"][key] = store_original(local,assets[key],lat,lon,values)
                    parity[key] = proof
                    receipt["parity"] = parity
                    save(p,receipt)
            if parity_budget and key not in parity:
                parity[key],_ = original_parity(assets[key],cycle,lead,lat,lon,values,
                                                parity_budget-sum(r["bytes"] for r in parity.values()))
                receipt["parity"] = parity
                save(p,receipt)
        receipt["status"] = "COMPLETE" if len(receipt["fields"])==3 else "INCOMPLETE"
    except (OSError, ValueError, requests.RequestException, KeyError, StopIteration) as exc:
        receipt["status"] = "INCOMPLETE"
        receipt["error"] = f"{type(exc).__name__}: {str(exc).split(' for url:')[0][:180]}"
    finally:
        receipt["seconds"] = receipt.get("seconds",0)+perf_counter()-timer
        save(p,receipt)
    return receipt


class IndexedBudget:
    def __init__(self, settings="transport_repair_config.json", ledger="transport_repair_budget.json"):
        self.lock = Lock()
        self.path = OUT/ledger
        self.settings = OUT/settings
        config = read_json(self.settings)
        self.limit = config["max_reserved_bytes"]
        self.lead = config.get("preferred_indexed_lead")
        self.workers = config["workers"]
        self.sha256 = digest(self.settings)
        saved = read_json(self.path) if self.path.exists() else {}
        if saved and saved["config_sha256"]!=self.sha256:
            raise ValueError("Indexed acquisition budget changed")
        self.used = saved.get("reserved_bytes",0)

    def reserve(self, size):
        with self.lock:
            if self.used+size>self.limit:
                raise ValueError("Indexed acquisition capacity reached")
            self.used += size
            save(self.path,dict(reserved_bytes=self.used,config_sha256=self.sha256))


def repair(config,sources):
    start = perf_counter()
    path = OUT/"acquisition.json"
    previous = read_json(path)
    if "repair" in previous:
        return
    original = OUT/"acquisition_initial.json"
    if original.exists() and digest(original)!=digest(path):
        raise ValueError("First regional acquisition ledger changed")
    if not original.exists():
        atomic(original,path.read_text(encoding="utf-8"))
    grid = read_json(ROOT/"V3A_DATASET_VERSION.json")["weather_grid"]
    inputs = {r["issue"]:r for r in sources}
    requested = [r for r in previous["rows"] if r["status"]=="INCOMPLETE" and
                 len(r.get("delivery",{}).get("assets",{}))==3]
    budget = IndexedBudget()
    prior_used = budget.used

    def recover(row):
        issue,cycle = map(utc,(row["issue"],row["cycle"]))
        receipt_path = OUT/"receipts"/f"{issue:%Y%m%d}.json"
        receipt = read_json(receipt_path)
        if receipt["status"]=="COMPLETE":
            return receipt
        lat,lon = original_grid(inputs[row["issue"]])
        direct = receipt.setdefault("direct_recovery",{})
        for lead in config["leads_hours"]:
            key = str(lead)
            if key in receipt["fields"] or key in direct or key in receipt.get("direct_primary",{}):
                continue
            asset = row["delivery"]["assets"][key]
            try:
                if not asset["verified"]:
                    raise ValueError("Unverified original object")
                proof,values = original_parity(asset,cycle,lead,lat,lon,None,8_000_000,budget.reserve)
                crop(lat,lon,values,grid)
                receipt["fields"][key] = store_original(cache_path(cycle,lead),asset,lat,lon,values)
                direct[key] = dict(status="COMPLETE",**proof)
            except (OSError,ValueError,requests.RequestException) as exc:
                direct[key] = dict(status="INCOMPLETE",error=f"{type(exc).__name__}: {str(exc)[:150]}")
            save(receipt_path,receipt)
        receipt["status"] = "COMPLETE" if len(receipt["fields"])==3 else "INCOMPLETE"
        save(receipt_path,receipt)
        return receipt

    with ThreadPoolExecutor(budget.workers) as pool:
        repaired = {r["issue"]:r for r in pool.map(recover,sorted(requested,key=lambda r:(-len(r["fields"]),r["issue"])))}
    previous["rows"] = [repaired.get(r["issue"],r) for r in previous["rows"]]
    previous["repair"] = dict(seconds=perf_counter()-start,issues_attempted=len(requested),
                              recovered_issues=sum(r["status"]=="COMPLETE" for r in repaired.values()),
                              reserved_bytes=budget.used-prior_used,config_sha256=budget.sha256)
    save(path,previous)
    print(f"Indexed repair recovered {previous['repair']['recovered_issues']}/{len(requested)} issues",flush=True)


def run(stage,prefer_indexed=False):
    started = perf_counter()
    config, previous, sources, _ = preflight()
    if stage=="pilot":
        rows = []
        for source in sources:
            if source["issue"][:10] in config["pilot_issues"]:
                used = sum(x["bytes"] for r in rows for x in r.get("parity",{}).values())
                rows.append(transfer(source,config,previous,parity_budget=config["budget"]["max_pilot_original_bytes"]-used))
        success = len(rows)==3 and all(r["status"]=="COMPLETE" and len(r.get("parity",{}))==3 for r in rows)
        save(OUT/"pilot.json",dict(status="PASSED" if success else "FAILED",rows=rows,seconds=perf_counter()-started))
        print([(r["issue"][:10],r["status"],r.get("error"),list(r.get("parity",{}))) for r in rows],flush=True)
        if not success:
            raise ValueError("Bounded physical-field pilot did not pass")
    elif stage=="repair":
        repair(config,sources)
    else:
        pilot = OUT/"pilot.json"
        if read_json(pilot)["status"]!="PASSED":
            raise ValueError("Regional scope requires a passing source-parity pilot")
        budget = IndexedBudget() if prefer_indexed else None
        with ThreadPoolExecutor(config["budget"]["workers"]) as pool:
            rows = list(pool.map(lambda src:transfer(src,config,previous,preferred_indexed=budget),sources))
        attempts = sum(len(r["attempts"]) for r in rows)
        if attempts>config["budget"]["max_regional_downloads"]:
            raise ValueError("Acquisition exceeded declared request budget")
        save(OUT/"acquisition.json",dict(config_sha256=digest(CONFIG),plan_sha256=digest(OUT/"plan.json"),
                                        pilot_sha256=digest(pilot),rows=rows,seconds=perf_counter()-started,
                                        indexed_reserved_bytes=budget.used if budget else 0))
        print(f"Complete {sum(r['status']=='COMPLETE' for r in rows)}/{len(rows)} issues across {attempts} subset requests",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("pilot","acquire","repair"))
    parser.add_argument("--prefer-indexed",action="store_true")
    args = parser.parse_args()
    run(args.stage,args.prefer_indexed)
