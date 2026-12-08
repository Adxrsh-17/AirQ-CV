"""Bounded Sentinel-2 tile execution against the sealed V3 pilot grid."""

import argparse
from datetime import timedelta
import json
from pathlib import Path
import threading
import time
from uuid import uuid4

import numpy as np
import rasterio
from rasterio import Affine
from rasterio.warp import reproject
from rasterio.windows import Window

from airq_s2_earthsearch.assets import WindowCache, atomic_json, select_items, sha, source_assets
from airq_s2_earthsearch.native import FIELDS, INDICES, METHOD, NATIVE_BANDS, Geometry, compose, optical_scene
from airq_s2_earthsearch.pipeline import Grid, METRIC_CRS, analysis_mapping, norm_index
from airq_s2_earthsearch.source_index import IndexedWindowCache, SourceIndex

from .contract import ROOT, SAFE_CUTOFF, digest, read_json, utc
from .verify import check_arrays

METHOD_NEAREST = "benchmark_nearest_60m_common_six"
IO_OPTIONS = {
    "legacy90": {"GDAL_HTTP_TIMEOUT":"90", "GDAL_NUM_THREADS":"2"},
    "original25": {"GDAL_HTTP_TIMEOUT":"25", "GDAL_NUM_THREADS":"2"},
    "bounded": {"GDAL_HTTP_TIMEOUT":"120", "GDAL_NUM_THREADS":"1", "GDAL_HTTP_VERSION":"1.1",
                "GDAL_HTTP_MULTIPLEX":"NO", "GDAL_HTTP_MAX_TOTAL_CONNECTIONS":"2",
                "GDAL_HTTP_MAX_CACHED_CONNECTIONS":"2", "GDAL_HTTP_TCP_KEEPALIVE":"YES"},
}


def preflight(pilot, issue, row, col, size, policy, *, width=None):
    plan = read_json(pilot / "plan.json")
    config_path = pilot / "source_snapshot/pilot.json"
    if (plan["final_access"] or digest(config_path) != plan["config_sha256"] or
            digest(pilot / "domain.npy") != plan["domain_sha256"]):
        raise ValueError("V3 pilot metadata or domain does not match its seal")
    cfg = read_json(config_path)["s2"]
    [context] = [p for p in plan["planned"] if p["kind"] == "s2" and utc(p["issue"]) == issue]
    end = utc(context["end"])
    if issue.date() >= SAFE_CUTOFF or end + timedelta(days=cfg["latency_assumption_days"]) != issue:
        raise ValueError("Optical pilot timing differs from the sealed V3 plan")
    start = {"rolling30": utc(context["start"]), "last5": end-timedelta(days=5),
             "season": utc("2020-09-01T00:00:00Z") if issue.year == 2021 else utc("2022-06-01T00:00:00Z")}[policy]
    if policy == "season":
        end = {2021: utc("2020-12-01T00:00:00Z"), 2022: utc("2022-09-01T00:00:00Z")}[issue.year]
    spec = plan["grid"]
    width = size if width is None else width
    if not (1 <= size <= 10 and 1 <= width <= 10 and
            0 <= row <= spec["height"]-size and 0 <= col <= spec["width"]-width):
        raise ValueError("Expected a bounded pilot tile of at most ten cells on each side")
    grid = Grid(spec["crs"], Affine(*spec["transform"]) @ Affine.translation(col,row), width, size)
    domain = np.load(pilot / "domain.npy", allow_pickle=False)[row:row+size,col:col+width]
    return grid, domain, cfg, start, end, plan


def area_scene(store, assets, safe, geometry, policy):
    scl = store.read(assets["SCL"], safe, "SCL")
    return optical_scene(geometry, scl, lambda name: store.read(assets[name], safe, name),
                         policy["minimum_clear_cell_fraction"], clear_classes=policy["scl_classes"])


def sample_scene(store, assets, safe, grid, domain):
    fine, fw, fh, indices, inside, _ = analysis_mapping(grid, Window(0,0,grid.width,grid.height), 60)
    n = domain.size
    footprint = inside.copy()
    footprint[inside] &= domain.ravel()[indices[inside]]

    def sampled(band):
        raw = store.read(assets[band], safe, band)
        if not raw.data.size:
            return np.full((fh,fw), np.nan, np.float32)
        dst = np.full((fh,fw), np.nan, np.float32)
        reproject(np.where(raw.valid, raw.data, np.nan), dst, src_transform=raw.transform,
                  src_crs=raw.crs, dst_transform=fine, dst_crs=METRIC_CRS, src_nodata=np.nan, dst_nodata=np.nan)
        return dst

    scl = sampled("SCL")
    observed = footprint & (scl > 0)
    clear = observed & np.isin(scl, (4,5,6))
    common = clear.copy()
    sums = np.zeros((len(FIELDS),n), np.float64)
    counts = np.zeros((len(FIELDS),n), np.uint32)
    if clear.any():
        reflectance = {band: sampled(band) for band in NATIVE_BANDS}
        common &= np.logical_and.reduce([np.isfinite(a) for a in reflectance.values()])
        out = list(reflectance.values()) + [norm_index(reflectance[a],reflectance[b]) for a,b in INDICES.values()]
        for i,a in enumerate(out):
            ok = common & np.isfinite(a)
            sums[i] = np.bincount(indices[ok], weights=a[ok], minlength=n)
            counts[i] = np.bincount(indices[ok], minlength=n)
    return (sums.reshape(len(FIELDS),*domain.shape), counts.reshape(len(FIELDS),*domain.shape),
            np.bincount(indices[clear], minlength=n).reshape(domain.shape),
            np.bincount(indices[observed], minlength=n).reshape(domain.shape))


def compose_sampled(windows, counts, domain, candidates):
    samples = np.sum(counts, axis=0)
    averages = np.divide(np.sum(windows, axis=0), samples, out=np.full(samples.shape, np.nan), where=samples>0)
    # Recover the sampled aggregate and per-field contributing granules separately.
    present = [np.where(n>0, averages, np.nan) for n in counts]
    payload, _ = compose(present, [np.where(n>0, 1., 0.) for n in counts], domain, candidates=candidates)
    return payload, np.full(samples.shape, np.nan, np.float32)


def save_npz(path, **arrays):
    tmp = path.with_suffix(f".{uuid4().hex}.tmp")
    with tmp.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(path)


def memory_monitor():
    # Win32 process PeakWorkingSetSize is sampled via the process handle, not machine RAM.
    import ctypes
    from ctypes import wintypes
    if not hasattr(ctypes, "windll"):
        import resource
        return lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(key, ctypes.c_size_t) for key in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
            "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.windll.kernel32.GetCurrentProcess
    kernel.restype = wintypes.HANDLE
    handle = kernel()
    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    query.restype = wintypes.BOOL
    def peak():
        result = query(handle, ctypes.byref(counters), counters.cb)
        return int(counters.PeakWorkingSetSize) if result else None
    return peak


def run(args):
    started = time.perf_counter()
    peak_bytes = memory_monitor()
    issue = utc(args.issue)
    grid, domain, policy, start, end, plan = preflight(args.pilot, issue, args.row, args.col, args.size, args.policy,
                                                       width=args.width)
    schema_path = ROOT / "V3_FEATURE_SCHEMA.json"
    schema = read_json(schema_path)
    if schema["canonical_order"] != list(FIELDS) or schema["grid"] != plan["grid"]:
        raise ValueError("V3 optical schema differs from the sealed grid or field order")
    if args.method == "nearest" and args.policy == "season":
        raise ValueError("Seasonal execution uses native-only feature sums in this pilot")
    items = read_json(args.items)["features"]
    if args.cohort:
        items = [i for i in items if i["id"].split("_")[1] == args.cohort]
    selected, excluded = select_items(items, start, end, issue)
    args.out.mkdir(parents=True, exist_ok=True)
    lock = args.out / "run.json"
    identity = dict(grid=grid.metadata(), issue=args.issue, start=start.isoformat(), end=end.isoformat(),
                    parent_offset=[args.row,args.col], policy=args.policy, items_sha256=sha(args.items),
                    plan_sha256=digest(args.pilot / "plan.json"), excluded=excluded, cohort=args.cohort,
                    method=METHOD if args.method == "area" else METHOD_NEAREST,
                    io_profile=args.io_profile, io_options=IO_OPTIONS[args.io_profile],
                    indexed_windows=args.source_index is not None, offline_only=args.cache_only,
                    feature_schema_sha256=digest(schema_path),
                    sealed_asset_plan_sha256=sha(args.assets) if args.assets else None,
                    pipeline_sha256={Path(f).name:digest(f) for f in (__file__,
                        __import__("airq_s2_earthsearch.native",fromlist=["Geometry"]).__file__,
                        __import__("airq_s2_earthsearch.assets",fromlist=["WindowCache"]).__file__,
                        __import__("airq_s2_earthsearch.radiometry",fromlist=["Calibration"]).__file__)},
                    selected=[x["id"] for x in selected], final_access=False)
    identity = json.loads(json.dumps(identity))
    if lock.exists() and read_json(lock) != identity:
        raise ValueError("Existing task environment differs from the frozen run")
    if not lock.exists():
        atomic_json(lock, identity)
    if (args.out / "record.json").exists():
        receipt = read_json(args.out / "record.json")
        if sha(args.out / "arrays.npz") != receipt["arrays_sha256"] or sha(args.out / "support.npz") != receipt["support_sha256"] or read_json(lock) != {k:receipt[k] for k in identity}:
            raise ValueError("Completed tile failed checksum verification")
        print(f"Verified completed tile: {args.out}", flush=True)
        return
    predetermined = read_json(args.assets) if args.assets else None
    if args.cache_only and args.source_index is None:
        raise ValueError("--cache-only requires --source-index")
    if args.source_index is not None:
        index = SourceIndex(args.source_index)
        for directory in [args.cache,*args.read_cache]:
            index.index_cache(directory)
        for item in selected:
            index.acquisition(item)
        store = IndexedWindowCache(args.cache,grid,index,cache_only=args.cache_only)
    else:
        store = WindowCache(args.cache, grid)
    geometry = Geometry(grid, domain)
    values, supports, clears, observed, lineage = [], [], [], [], []
    stage_started = time.perf_counter()
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.jp2",
                      GDAL_HTTP_MAX_RETRY="2", GDAL_HTTP_RETRY_DELAY="1",
                      GDAL_HTTP_CONNECTTIMEOUT="10", GDAL_CACHEMAX=64*1024*1024,
                      GDAL_HTTP_MULTIRANGE="SERIAL", **IO_OPTIONS[args.io_profile]):
        for item in selected:
            p = item["properties"]
            safe = p["s2:product_uri"]
            asset_map = predetermined[item["id"]] if predetermined else source_assets(item, ("SCL", *NATIVE_BANDS), args.metadata)
            path = args.out/f"{item['id']}.npz"
            info = dict(stac_id=item["id"], product=safe, acquisition=p["datetime"],
                        generation=p["s2:generation_time"], index_creation=p.get("created"),
                        baseline=p["s2:processing_baseline"], cloud_percent=p.get("eo:cloud_cover"), assets=asset_map)
            marker = path.with_suffix(".json")
            if path.exists() and marker.exists():
                saved = read_json(marker)
                if saved["sha256"] != sha(path) or saved["source"] != info:
                    raise ValueError("Invalid granule checkpoint")
                with np.load(path, allow_pickle=False) as d:
                    v, cov, clear, seen = (d[key] for key in ("value","coverage","clear","observed"))
                seconds = saved["seconds"]
            else:
                t = time.perf_counter()
                calculation = (area_scene(store,asset_map,safe,geometry,policy) if args.method == "area" else
                               sample_scene(store,asset_map,safe,grid,domain))
                v, cov, clear, seen = calculation
                seconds = time.perf_counter()-t
                save_npz(path, value=v, coverage=cov, clear=clear, observed=seen)
                atomic_json(marker, dict(source=info, sha256=sha(path), seconds=seconds))
            values.append(v)
            supports.append(cov)
            clears.append(clear)
            observed.append(seen)
            lineage.append(dict(**info, seconds=seconds, granule_sha256=sha(path)))
            print(f"{args.out.name} {item['id']} {seconds:.2f}s, opened={store.opens}, cached={store.hits}", flush=True)
    scene_stage = time.perf_counter() - stage_started
    aggregation_started = time.perf_counter()
    if args.method == "area" or not values:
        payload, cover = compose(values, supports, domain, candidates=len(items))
    else:
        payload, cover = compose_sampled(values, supports, domain, len(items))
    composition_seconds = time.perf_counter() - aggregation_started
    save_npz(args.out / "arrays.npz", **payload)
    save_npz(args.out / "support.npz", mean_accepted_area_fraction=cover, scene_clear=np.asarray(clears),
             scene_observed=np.asarray(observed), scene_ids=np.array([i["id"] for i in selected]), domain=domain)
    with np.load(args.out / "arrays.npz", allow_pickle=False) as stored:
        check_arrays(stored, domain.shape, domain, FIELDS, len(selected), len(items))
    result = dict(**identity, fields=list(FIELDS), units=dict.fromkeys(FIELDS,"1"), sources=lineage,
                  contributor_definition="Field-qualified distinct granules", publication_verified=False,
                  arrays_sha256=sha(args.out/"arrays.npz"), support_sha256=sha(args.out/"support.npz"),
                  science_status="BOUNDED_PROVIDER_VALIDATION", statewide_complete=False,
                  seconds=time.perf_counter()-started, peak_rss_bytes=peak_bytes(), remote_asset_opens=store.opens,
                  downloaded_native_window_pixels=store.decoded_pixels, cache_hits=store.hits,
                  covering_window_hits=getattr(store,"covering_hits",0),
                  timings=dict(**store.timings, **geometry.timings, scene_stage_seconds=scene_stage,
                               composition_seconds=composition_seconds),
                  valid_cells_per_field=payload["valid"].sum(axis=(1,2)).tolist(), domain_cells=int(domain.sum()))
    atomic_json(args.out / "record.json", result)
    print(f"{args.out.name}: {len(selected)} scenes, valid cells {result['valid_cells_per_field']}, {result['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("pilot", "items", "metadata", "cache", "out"):
        p.add_argument(f"--{opt}", type=Path, required=True)
    p.add_argument("--assets", type=Path)
    p.add_argument("--source-index", type=Path)
    p.add_argument("--read-cache", type=Path, action="append", default=[])
    p.add_argument("--cache-only", action="store_true")
    p.add_argument("--issue", required=True)
    for opt in ("row", "col", "size"):
        p.add_argument(f"--{opt}", type=int, required=True)
    p.add_argument("--width", type=int, help="Optional width for rectangular edge tiles")
    p.add_argument("--cohort", help="Fixed MGRS tile for scaling only")
    p.add_argument("--method", choices=("area","nearest"), default="area")
    p.add_argument("--io-profile", choices=tuple(IO_OPTIONS), default="legacy90")
    p.add_argument("--policy", choices=("rolling30","last5","season"), default="rolling30")
    run(p.parse_args())
