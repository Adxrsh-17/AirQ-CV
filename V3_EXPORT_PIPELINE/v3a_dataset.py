"""Read-only validation and causal sample construction for the scoped V3A archive."""

import argparse
from collections import Counter
import csv
from datetime import timedelta
import json
from pathlib import Path
import re
from uuid import uuid4

import numpy as np
from pyproj import Transformer
from rasterio import Affine

from .contract import PRODUCTS, digest, ee_time, read_json, utc, z
from .v3a import preflight
from .verify import verify_product

HORIZONS = (5,10,15,30,60,120)
MANIFEST_FIELDS = ["kind","product","start_utc","end_exclusive_utc","issue_utc","status","source_collection",
                   "source_band","units","valid_cells","domain_cells","coverage","negative_cells","exact_zeros",
                   "eligible_sources","latest_l3_processing_utc","assumed_predictor_ready_utc",
                   "known_processing_orbits","attempts","wall_seconds","transport_bytes","saved_bytes",
                   "array_sha256","record","detail"]


def atomic(path, content):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(f".{uuid4().hex}.tmp")
    temp.write_text(content,encoding="utf-8",newline="")
    temp.replace(path)


def csv_write(path, rows, columns):
    from io import StringIO
    stream=StringIO(newline="")
    writer=csv.DictWriter(stream,fieldnames=columns,lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic(path,stream.getvalue())


def gas_availability(record, lag_days):
    """A retrospective cutoff, with known L3 processing enforced as a lower bound."""
    cutoff=utc(record["end"])+timedelta(days=lag_days)
    times=[]
    for source in record["source_records"]:
        raw=source["properties"].get("L3_PROCESSING_TIME")
        if raw is None:
            continue
        time=ee_time(raw) if isinstance(raw,(int,float)) else utc(raw)
        if time<utc(source["timestamp_utc"]):
            raise ValueError("Level-3 processing time precedes observation")
        times.append(time)
    latest=max(times,default=None)
    return max(cutoff,latest) if latest else cutoff, latest, len(times)


def weather_lookup(grid, native, domain):
    rows, cols=np.indices(grid.shape)
    x,y=grid.affine @ (cols+0.5,rows+0.5)
    lon,lat=Transformer.from_crs(grid.crs,native["crs"],always_xy=True).transform(x,y)
    col,row=(~Affine(*native["transform"])) @ (lon,lat)
    row,col=np.floor(row).astype(int),np.floor(col).astype(int)
    if not np.all(((row>=0)&(row<native["height"])&(col>=0)&(col<native["width"]))[domain]):
        raise ValueError("ERA5 native crop does not contain all in-domain gas cell centers")
    return np.stack([np.where(domain,row,-1),np.where(domain,col,-1)]).astype(np.int16)


def read_archive(run, *, context=None, resolve=None, manifest_root=None):
    plan,cfg,_,grid,domain=preflight(run) if context is None else context
    dates=[utc(row["start"]) for row in plan["planned"] if row["kind"]=="s5p" and row["product"]==PRODUCTS[0]]
    position={date:i for i,date in enumerate(dates)}
    assert len(set(dates))==len(dates) and all(b-a==timedelta(days=5) for a,b in zip(dates,dates[1:]))
    g=np.full((len(dates),len(PRODUCTS),*domain.shape),np.nan,np.float32)
    counts=np.zeros(g.shape,np.uint16)
    source_valid=np.zeros(g.shape,bool)
    ready={}
    invalid=[]
    measured=[]
    wx={}
    wx_counts={}
    wx_valid={}
    native=plan.get("weather_grid")
    if native is None:
        native=read_json(run.parent/"V3_PILOT_20261124_live5/weather/2022-11-11/record.json")["grid"]
    lookup=weather_lookup(grid,native,domain)
    for row in plan["planned"]:
        archive, original = (run,row) if resolve is None else resolve(plan,row)
        folder=archive/original["directory"]
        group=sorted((run/"attempts"/row["directory"]).glob("*.started.json"))
        item=dict(kind=row["kind"],product=row["product"],start_utc=row["start"],end_exclusive_utc=row["end"],
                  issue_utc=row["issue"],status="NOT RUN",attempts=len(group))
        if not (folder/"record.json").is_file():
            records=sorted((run/"attempts"/row["directory"]).glob("*.result.json"))
            if group:
                item["status"]="FAILED" if records and len(group)==len(records) else "INCONCLUSIVE"
                item["detail"]=read_json(records[-1]).get("error", "") if records else "Attempt started without a published receipt"
            invalid.append(item)
            continue
        try:
            check=verify_product(archive,original,cfg,grid,domain)
            record=read_json(folder/"record.json")
            with np.load(folder/"arrays.npz",allow_pickle=False) as data:
                if row["kind"]=="s5p":
                    i,j=position[utc(row["start"])],PRODUCTS.index(row["product"])
                    available,latest,known=gas_availability(record,plan["gas_lag_days"])
                    g[i,j],counts[i,j]=data["values"][0],data["contributor_count"][0]
                    source_valid[i,j]=data["valid"][0]
                    ready[i,j]=available
                    item.update(assumed_predictor_ready_utc=z(available),
                                latest_l3_processing_utc=z(latest) if latest else "", known_processing_orbits=known)
                else:
                    if record["grid"]!=native or utc(row["end"])+timedelta(days=cfg["weather"]["latency_assumption_days"])!=utc(row["issue"]):
                        raise ValueError("ERA5 grid or as-of join changed")
                    i=position[utc(row["issue"])]
                    wx[i]=data["values"]
                    wx_counts[i]=data["contributor_count"]
                    wx_valid[i]=data["valid"]
                    item["assumed_predictor_ready_utc"]=row["issue"]
            item.update(status="MEASURED",source_collection=check["source_collection"],source_band=check["source_band"],
                        units=check["units"],valid_cells=check["n_valid_cells"],domain_cells=check["n_domain_cells"],
                        coverage=check["coverage"],negative_cells=check["negative_cells"],exact_zeros=check["exact_zeros"],
                        eligible_sources=check["n_eligible_sources"],wall_seconds=record["elapsed_seconds"],
                        transport_bytes=record.get("transport_bytes"),saved_bytes=sum((folder/f).stat().st_size for f in ("record.json","arrays.npz")),
                        array_sha256=check["arrays_sha256"],record=str((folder/"record.json").relative_to(manifest_root or run)))
            if resolve is not None:
                item.update(reused=archive != run, receipt_sha256=digest(folder/"record.json"),
                            source_plan_sha256=record["plan_sha256"])
            measured.append(item)
        except (KeyError,TypeError,ValueError,OSError,AssertionError) as exc:
            item.update(status="FAILED",detail=re.sub(r"https?://\S+","[url]",str(exc))[:250])
            invalid.append(item)
    ledger={(i["kind"],i["product"],i["start_utc"],i["issue_utc"]):i for i in [*measured,*invalid]}
    ordered=[ledger[(row["kind"],row["product"],row["start"],row["issue"])] for row in plan["planned"]]
    return dict(plan=plan,dates=dates,domain=domain,gas=g,counts=counts,source_valid=source_valid,ready=ready,weather=wx,
                weather_counts=wx_counts,weather_valid=wx_valid,lookup=lookup,rows=ordered)


def histories(data):
    g=data["gas"]
    values=np.full(g.shape,np.nan,np.float32)
    anchors=np.full(g.shape,-1,np.int16)
    dates=data["dates"]
    five_days=timedelta(days=5)
    for j in range(len(PRODUCTS)):
        available=sorted((max(ready,dates[k]+five_days),k) for (k,p),ready in data["ready"].items() if p==j)
        previous=np.full(g.shape[2:],np.nan,np.float32)
        indices=np.full(g.shape[2:],-1,np.int16)
        next_row=0
        for i,issue in enumerate(dates):
            while next_row<len(available) and available[next_row][0]<=issue:
                k=available[next_row][1]
                cells=(indices<k)&np.isfinite(g[k,j])
                previous[cells]=g[k,j][cells]
                indices[cells]=k
                next_row+=1
            values[i,j]=previous
            anchors[i,j]=indices
    return values,anchors


def forecast_pairs(data,anchors):
    detail=[]
    summary=[]
    for lead in HORIZONS:
        step=lead//5-1
        for j,product in enumerate(PRODUCTS):
            nlabel=nweather=ncausal=ncell=0
            for i,issue in enumerate(data["dates"][:len(data["dates"])-step]):
                k=i+step
                start=issue+timedelta(days=lead-5)
                end=issue+timedelta(days=lead)
                if data["dates"][k]!=start or end-start!=timedelta(days=5):
                    raise ValueError("Issue-to-target horizon mapping crosses a cadence gap")
                label=np.isfinite(data["gas"][k,j])
                weather=i in data["weather"]
                observed=int(label.sum())
                paired=int((label & (anchors[i,j]>=0)).sum()) if weather else 0
                measured=(k,j) in data["ready"]
                nlabel+=measured and observed>0
                nweather+=measured and observed>0 and weather
                ncausal+=paired>0
                ncell+=paired
                detail.append(dict(product=product,horizon_days=lead,issue_utc=z(issue),target_start_utc=z(start),
                                   target_end_exclusive_utc=z(end),target_row_measured=measured,valid_target_cells=observed,
                                   weather_issue_verified=weather,causal_history_and_target_cells=paired,
                                   status="MEASURED" if paired else "INCONCLUSIVE" if measured else "NOT RUN"))
            summary.append(dict(product=product,horizon_days=lead,nominal_calendar_pairs=len(data["dates"])-step,
                                valid_target_origins=nlabel,target_and_era5_origins=nweather,
                                origins_with_causal_history_and_era5=ncausal,valid_matched_cells=ncell))
    return detail,summary


def report(run, output):
    data=read_archive(run)
    _,anchors=histories(data)
    details, pairs=forecast_pairs(data,anchors)
    output.mkdir(parents=True,exist_ok=True)
    csv_write(output/"dataset_manifest.csv",data["rows"],MANIFEST_FIELDS)
    csv_write(output/"forecast_pairs.csv",details,list(details[0]))
    csv_write(output/"forecast_pair_totals.csv",pairs,list(pairs[0]))
    quality={}
    for j,product in enumerate(PRODUCTS):
        x=[item for item in data["rows"] if item["product"]==product and item["status"]=="MEASURED"]
        v=data["gas"][:,j]; finite=np.isfinite(v)
        count=len(x)*int(data["domain"].sum())
        values=v[finite]
        used=data["counts"][:,j][finite]
        quality[product]=dict(rows=len(x),possible_domain_cells=count,valid=int(finite.sum()),missing=count-int(finite.sum()),
                              negative=int((values<0).sum()),zeros=int((values==0).sum()),
                              min_value=float(values.min()) if values.size else None,max_value=float(values.max()) if values.size else None,
                              min_contributors=int(used.min()) if used.size else None,max_contributors=int(used.max()) if used.size else None,
                              coverage_min=min((r["coverage"] for r in x),default=None),coverage_max=max((r["coverage"] for r in x),default=None))
    weather_rows=[i for i in data["rows"] if i["kind"]=="weather" and i["status"]=="MEASURED"]
    weather_quality=[]
    if weather_rows:
        wx=read_json(run/weather_rows[0]["record"])
        stack=np.stack([data["weather"][i] for i in sorted(data["weather"])])
        for name,values in zip(wx["fields"],stack.transpose(1,0,2,3),strict=True):
            weather_quality.append(dict(field=name,unit=wx["units"][name],min=float(values.min()),max=float(values.max()),
                                        finite_cells=int(np.isfinite(values).sum()),negative_cells=int((values<0).sum())))
    executed=[read_json(p) for p in sorted(run.glob("execution_*.json"))]
    statuses=Counter(item["status"] for item in data["rows"])
    result=dict(status="MEASURED" if statuses["MEASURED"]==len(data["rows"]) else "INCONCLUSIVE",rows=statuses,
                expected_five_day_intervals=len(data["dates"]),verified_complete_intervals=sum(
                    i in data["weather"] and all((i,j) in data["ready"] for j in range(len(PRODUCTS))) for i in range(len(data["dates"]))),
                matrix_grid=data["plan"]["grid"],valid_spatial_era5_mapping=True,quality=quality,pairs=pairs,
                weather_fields=weather_quality,
                runtime_seconds=sum(x["wall_seconds"] for x in executed),
                transport_bytes=sum((r.get("transport_bytes") or 0) for r in data["rows"]),
                artifact_bytes=sum(r.get("saved_bytes",0) for r in data["rows"]),publication_verified=False,final_access=False)
    if result["status"]=="MEASURED":
        pack=output/"v3a_2023_unscaled.npz"
        staging=pack.with_suffix(f".{uuid4().hex}.tmp")
        ready=np.array([[z(data["ready"][i,j]) for j in range(len(PRODUCTS))] for i in range(len(data["dates"]))])
        with staging.open("xb") as stream:
            np.savez_compressed(stream,gas_columns=data["gas"],gas_valid=data["source_valid"],
                gas_contributor_count=data["counts"],gas_assumed_ready_utc=ready,products=np.array(PRODUCTS),
                era5_values=stack,era5_valid=np.stack([data["weather_valid"][i] for i in range(len(data["dates"]))]),
                era5_fields=np.array(wx["fields"]),era5_contributor_count=np.stack(
                    [data["weather_counts"][i] for i in range(len(data["dates"]))]),era5_native_cell_index=data["lookup"],
                domain=data["domain"],issue_utc=np.array([z(d) for d in data["dates"]]),
                target_start_utc=np.array([z(d) for d in data["dates"]]),
                target_end_exclusive_utc=np.array([z(d+timedelta(days=5)) for d in data["dates"]]))
        staging.replace(pack)
        result["unscaled_bundle"]=dict(size_bytes=pack.stat().st_size,sha256=digest(pack),path=pack.name)
    atomic(output/"quality.json",json.dumps(result,indent=2,allow_nan=False)+"\n")
    return data,result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    argv=parser.parse_args()
    _,result=report(argv.run,argv.out)
    print(json.dumps({k:result[k] for k in ("status","rows","verified_complete_intervals","runtime_seconds")},indent=2))
