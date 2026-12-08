"""Scoped, resumable 2023 gas and ERA5 pilot using the preserved V3 kernels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import re
import shutil
import time
from functools import partial
from uuid import uuid4

import numpy as np

from .contract import HERE, ROOT, PRODUCTS, digest, load_boundary, read_json, target_grid, utc, write_json, z
from .covariates import weather_request, windows
from .execution_manifest import windows as historical_windows
from .pilot import arrays, error_summary, save_product
from .remote import initialize, s5p_request
from .verify import verify_product


PROJECT = "psyched-scene-453319-g3"
START = utc("2023-01-01T00:00:00Z")
STOP = utc("2024-01-01T00:00:00Z")
WORKLOAD = "airq-v3a-2023"
GAS_LAG_DAYS = 10
ATTEMPT_LIMIT = 3
BASE = ROOT / "experiments/V3_PILOT_20261124_live5"
_WORKER_EE = None


def rows(config):
    for start, end in historical_windows(config):
        if start < START or end > STOP:
            continue
        for product in PRODUCTS:
            yield dict(kind="s5p",product=product,start=z(start),end=z(end),issue="",
                       directory=f"s5p/{start.date()}/{product}")
        lo, hi = windows(start, config)[1]
        yield dict(kind="weather",product="weather",start=z(lo),end=z(hi),issue=z(start),
                   directory=f"weather/{start.date()}")


def prepare(run):
    if (run/"plan.json").exists():
        return preflight(run)
    original = read_json(BASE/"plan.json")
    snapshot = BASE/"source_snapshot"
    for name in ("pilot.json", "contract.py", "remote.py", "covariates.py", "verify.py"):
        if digest(snapshot/name) != original["source_sha256"][name] or digest(HERE/name) != digest(snapshot/name):
            raise ValueError(f"Scientific kernel differs from validated pilot: {name}")
    config = read_json(snapshot/"pilot.json")
    output = run/"source_snapshot"
    output.mkdir(parents=True, exist_ok=True)
    inputs = [snapshot/"pilot.json", snapshot/"tamil_nadu.geojson", *(HERE/f for f in
              ("contract.py", "remote.py", "covariates.py", "pilot.py", "verify.py", "v3a.py", "execution_manifest.py"))]
    for src in inputs:
        path = output/src.name
        if path.exists():
            if digest(src)!=digest(path):
                raise ValueError(f"Preparation snapshot changed: {src.name}")
        else:
            shutil.copyfile(src,path)
    boundary=load_boundary(output/"tamil_nadu.geojson")
    grid,domain=target_grid(config,boundary)
    if grid.metadata()!=original["grid"] or not np.array_equal(domain,np.load(BASE/"domain.npy",allow_pickle=False)):
        raise ValueError("V3A grid differs from the validated V3 grid")
    if not (run/"domain.npy").exists():
        with (run/"domain.npy").open("xb") as f:
            np.save(f,domain,allow_pickle=False)
    recipe={f.name:digest(output/f.name) for f in inputs}
    write_json(run/"plan.json",dict(schema="airq-v3a-contiguous-1",version=config["dataset_version"],project=PROJECT,
               since=z(START),until=z(STOP),grid=grid.metadata(),n_domain=int(domain.sum()),planned=list(rows(config)),
               source_sha256=recipe,domain_sha256=digest(run/"domain.npy"),legacy_plan_sha256=digest(BASE/"plan.json"),
               final_access=False,development_2024_access=False,optical=False,gas_lag_days=GAS_LAG_DAYS,
               availability="retrospective_lag_plus_recorded_processing_lower_bound"))
    return preflight(run)


def preflight(run):
    plan=read_json(run/"plan.json")
    snap=run/"source_snapshot"
    for name,h in plan["source_sha256"].items():
        if digest(snap/name)!=h:
            raise ValueError(f"Invalid plan snapshot: {name}")
    for name in ("remote.py","covariates.py","verify.py","contract.py"):
        if digest(HERE/name)!=plan["source_sha256"][name]:
            raise ValueError(f"Scientific runtime kernel changed: {name}")
    cfg=read_json(snap/"pilot.json")
    boundary=load_boundary(snap/"tamil_nadu.geojson")
    grid,domain=target_grid(cfg,boundary)
    if (plan["project"]!=PROJECT or plan["since"]!=z(START) or plan["until"]!=z(STOP) or
            plan["optical"] or plan["final_access"] or plan["development_2024_access"] or
            plan["planned"]!=list(rows(cfg)) or plan["grid"]!=grid.metadata() or
            digest(run/"domain.npy")!=plan["domain_sha256"] or
            not np.array_equal(domain,np.load(run/"domain.npy",allow_pickle=False))):
        raise ValueError("The 2023 scope, temporal schedule or domain does not match the sealed plan")
    return plan,cfg,boundary,grid,domain


class DataView:
    def __init__(self, data, workload=WORKLOAD):
        self.data=data
        self.bytes=0
        self.workload=workload

    def computePixels(self, request):
        body=self.data.computePixels(dict(request,workloadTag=self.workload))
        self.bytes+=len(body)
        return body


class EarthView:
    def __init__(self, ee, workload=WORKLOAD):
        self.ee=ee
        self.data=DataView(ee.data, workload)

    def __getattr__(self,name):
        return getattr(self.ee,name)


def fetch(ee, run, cfg, boundary, grid, domain, row, *, workload=WORKLOAD, check_extra=None):
    t=time.perf_counter()
    view=EarthView(ee, workload)
    start,end=utc(row["start"]),utc(row["end"])
    if row["kind"]=="s5p":
        spec=cfg["s5p"][row["product"]]
        image,fields,sources,candidates=s5p_request(view,spec,grid,start,end,cfg)
        payload, transport=arrays(view,image,fields,grid,domain,len(sources),len(candidates))
        native=grid
        units=dict(column=spec["units"],accepted_area_fraction="1",**spec["diagnostics"])
        extra=dict(source_collection=spec["collection"], source_band=spec["band"],
                   raw_candidate_inventory=candidates, upstream_gap_attribution="UNAVAILABLE_IN_EE_L3",
                   first_download_seconds=time.perf_counter()-t)
    else:
        spec=cfg["weather"]
        image,fields,sources,native=weather_request(view,spec,grid,boundary,start,end,utc(row["issue"]))
        payload,transport=arrays(view,image,fields,native,np.ones(native.shape,bool),24,len(sources))
        units=dict(**spec["instantaneous"],**spec["accumulation"])
        extra=dict(source_collection=spec["collection"],weather_scenario="A_LAGGED_REANALYSIS_RETROSPECTIVE",
                   assumed_lag_days=spec["latency_assumption_days"])
    folder=run/row["directory"]
    stage=run/"staging"/uuid4().hex
    stage.mkdir(parents=True)
    shutil.copyfile(run/"plan.json",stage/"plan.json")
    save_product(stage,row,native,fields,units,payload,dict(**extra,source_records=sources,
                 remote_tiff_sha256=transport,transport_bytes=view.data.bytes,publication_time_verified=False,
                 elapsed_seconds=time.perf_counter()-t,replay_passed=None,workload_tag=workload))
    checks=verify_product(stage,row,cfg,grid,domain)
    if check_extra is not None:
        check_extra(stage, row, checks)
    folder.parent.mkdir(parents=True,exist_ok=True)
    (stage/row["directory"]).rename(folder)
    (stage/"plan.json").unlink()
    parent=(stage/row["directory"]).parent
    while parent!=stage:
        parent.rmdir()
        parent=parent.parent
    stage.rmdir()
    return checks


def failed_type(error):
    text=str(error).lower()
    if any(x in text for x in ("invalid_grant","permission denied","not signed up","not registered","unauthenticated","403 forbidden")):
        return "access"
    if any(x in text for x in ("quota exceeded","resource_exhausted","429","rate limit")):
        return "quota"
    if any(x in text for x in ("timeout","timed out","deadline","500","502","503","504","internal error","connection")):
        return "transient"
    return "permanent"


def export_row(ee,run,cfg,boundary,grid,domain,row, *, workload=WORKLOAD, check_extra=None):
    folder=run/row["directory"]
    if (folder/"record.json").is_file():
        verify_product(run,row,cfg,grid,domain)
        return "REUSED"
    receipts=run/"attempts"/row["directory"]
    receipts.mkdir(parents=True,exist_ok=True)
    last="FAILED"
    existing=list(receipts.glob("*.started.json"))
    for attempt in range(len(existing)+1,ATTEMPT_LIMIT+1):
        prefix=f"{attempt:02d}"
        t=time.perf_counter()
        write_json(receipts/f"{prefix}.started.json",dict(row=row,started_utc=z(datetime.now(UTC))))
        try:
            print(f"START {row['directory']} {attempt}",flush=True)
            checks=fetch(ee,run,cfg,boundary,grid,domain,row,workload=workload,check_extra=check_extra)
            write_json(receipts/f"{prefix}.result.json",dict(status="MEASURED",elapsed_seconds=time.perf_counter()-t,
                       finished_utc=z(datetime.now(UTC)),verified=checks))
            print(f"MEASURED {row['directory']} {time.perf_counter()-t:.2f}s",flush=True)
            return "MEASURED"
        except Exception as e:
            last=failed_type(e)
            detail=re.sub(r"https?://\S+", "[url]", error_summary(e))
            write_json(receipts/f"{prefix}.result.json",dict(status="FAILED",category=last,error=detail,
                       elapsed_seconds=time.perf_counter()-t,finished_utc=z(datetime.now(UTC))))
            print(f"FAILED {row['directory']} {last}: {detail}",flush=True)
            if last not in {"quota","transient"} or attempt==ATTEMPT_LIMIT:
                break
            time.sleep(5*attempt)
    return last


def initialize_worker():
    global _WORKER_EE
    _WORKER_EE=initialize(PROJECT)
    _WORKER_EE.data.setMaxRetries(0)
    _WORKER_EE.data.setDeadline(120_000)
    _WORKER_EE.data.setWorkloadTag(WORKLOAD)


def worker_fetch(row,*,run,cfg,boundary,grid,domain):
    return export_row(_WORKER_EE,run,cfg,boundary,grid,domain,row)


def execute(run, workers, max_new):
    plan,cfg,boundary,grid,domain=preflight(run)
    remaining=[row for row in plan["planned"] if not (run/row["directory"]/"record.json").is_file()]
    for row in plan["planned"]:
        if (run/row["directory"]/"record.json").is_file():
            verify_product(run,row,cfg,grid,domain)
    if not remaining:
        return
    run_started=time.perf_counter()
    clock=datetime.now(UTC)
    done=[]
    chosen = remaining if max_new is None else remaining[:max_new]
    try:
        with ProcessPoolExecutor(max_workers=workers,initializer=initialize_worker) as pool:
            job=partial(worker_fetch,run=run,cfg=cfg,boundary=boundary,grid=grid,domain=domain)
            for offset in range(0,len(chosen),workers):
                batch=chosen[offset:offset+workers]
                result=list(pool.map(job,batch))
                done.extend(result)
                if "access" in result or all(v=="quota" for v in result):
                    break
    finally:
        write_json(run/f"execution_{clock.strftime('%Y%m%dT%H%M%S%f')}.json",dict(start_utc=z(clock),
                   end_utc=z(datetime.now(UTC)),wall_seconds=time.perf_counter()-run_started,workers=workers,
                   attempted_rows=len(done),outcomes=done,workload_tag=WORKLOAD,
                   runner_sha256=digest(HERE/"v3a.py")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","export"))
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--workers",type=int,choices=(1,2),default=1)
    p.add_argument("--max-new",type=int)
    args=p.parse_args()
    if args.max_new is not None and args.max_new<=0:
        p.error("--max-new must be positive")
    if args.action=="prepare":
        print(f"Planned {len(prepare(args.run)[0]['planned'])} 2023 gas and ERA5 rows")
    else:
        execute(args.run,args.workers,args.max_new)
