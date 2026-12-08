"""Plan the distinct multiyear V3A experiment using verified local rows and no remote calls."""

import argparse
from collections import Counter, defaultdict
from datetime import timedelta
import json
from pathlib import Path
from statistics import mean

from .contract import ROOT, PRODUCTS, digest, load_boundary, read_json, target_grid, utc, z
from .covariates import windows
from .execution_manifest import windows as historical_windows
from .v3a import BASE
from .v3a_dataset import atomic, csv_write, read_archive
from .verify import verify_product


def key(kind,product,start,end,issue):
    return kind,product,start,end,issue


def make_plan(run, output):
    data=read_archive(run)
    prior=read_json(BASE/"plan.json")
    cfg=read_json(BASE/"source_snapshot/pilot.json")
    grid,domain=target_grid(cfg,load_boundary(BASE/"source_snapshot/tamil_nadu.geojson"))
    compatible={}
    for row in prior["planned"]:
        if row["kind"]=="s2":
            continue
        check=verify_product(BASE,row,cfg,grid,domain)
        path=BASE/row["directory"]/"record.json"
        compatible[key(row["kind"],row["product"],row["start"],row["end"],row["issue"])]=(str(path.relative_to(ROOT)),check["arrays_sha256"])
    rates=defaultdict(list)
    for row in data["rows"]:
        if row["status"]!="MEASURED":
            continue
        k=key(row["kind"],row["product"],row["start_utc"],row["end_exclusive_utc"],row["issue_utc"])
        compatible[k]=(str((run/row["record"]).resolve().relative_to(ROOT)),row["array_sha256"])
        rates[row["product"]].append((row["wall_seconds"],row["saved_bytes"]))
    fold=utc("2024-01-01T00:00:00Z")
    schedule=[]
    omitted=[]
    split_counts=Counter()
    for start,end in historical_windows(cfg):
        if start<fold<end:
            omitted.append(dict(start=z(start),end=z(end),status="PLANNED_EXCLUSION"))
            continue
        split="train_2019_2023" if end<=fold else "development_2024"
        split_counts[split]+=1
        def append(kind,product,lo,hi,issue):
            k=key(kind,product,z(lo),z(hi),issue)
            available=compatible.get(k)
            schedule.append(dict(split=split,kind=kind,product=product,start_utc=z(lo),end_exclusive_utc=z(hi),
                issue_utc=issue,status="MEASURED" if available else "PLANNED",record=available[0] if available else "",
                arrays_sha256=available[1] if available else ""))
        for name in PRODUCTS:
            append("s5p",name,start,end,"")
        lo,hi=windows(start,cfg)[1]
        append("weather","weather",lo,hi,z(start))
    fields=list(schedule[0])
    output.mkdir(parents=True,exist_ok=True)
    csv_write(output/"multiyear_dry_manifest.csv",schedule,fields)
    planned=Counter(r["product"] for r in schedule if r["status"]=="PLANNED")
    estimate={name:dict(pending=count,mean_seconds=mean([a for a,_ in rates[name]]) if rates[name] else None,
                        estimated_pending_compressed_bytes=int(count*mean([b for _,b in rates[name]])) if rates[name] else None)
              for name,count in planned.items()}
    summary=dict(status="PLANNED",schedule_rows=len(schedule),target_windows_by_split=split_counts,omitted_boundary_crossers=omitted,
        measured_rows_by_product=Counter(row["product"] for row in schedule if row["status"]=="MEASURED"),
        pilot_plan_sha256=digest(run/"plan.json"),planning_only=True,development_2024_access=False,final_access=False,
        estimate_from_measured_2023_rows_per_product=estimate)
    atomic(output/"multiyear_plan.json",json.dumps(summary,indent=2,allow_nan=False))
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(make_plan(args.run,args.out),indent=2))
