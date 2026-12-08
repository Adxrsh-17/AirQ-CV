"""Bounded optical-context screen using verified native scenes and frozen V3A controls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import numpy as np
import requests
from rasterio.warp import transform_bounds

from airq_s2_earthsearch.pipeline import stac_search
from . import v3a_baselines as b
from .contract import ROOT, PRODUCTS, digest, read_json, utc
from .s2_native_validate import validate_tile
from .v3a_dataset import atomic, csv_write, histories
from .v3a_multiyear_baselines import csv_rows
from .v3a_residual import CONFIG as GAS_CONFIG, EVAL, PROTOCOL, prechecks, probe, replay_check, verify_seals

CONFIG = ROOT/"V3B_EXPERIMENT_CONFIG.json"
OUT = ROOT/"experiments/V3B_OPTICAL_20261125"
PILOT = ROOT/"experiments/V3_PILOT_20261124_live5"
VERSIONS = ROOT/"experiments/V3_S2_SCALING_20261124/observed_asset_versions.json"


def save(path, body):
    atomic(path,json.dumps(body,indent=2,allow_nan=False))


def scope(config):
    if (config["folds"]!=["fold_2022","fold_2023"] or config["lead_days"]!=5 or
            any(config[k] for k in ("development_2024_access","final_access","neural_fit","statewide_export"))):
        raise ValueError("Optical scope exceeds the approved bounded experiment")


def asset_keys(record):
    return sorted({a["href"] for s in record["sources"] for a in s["assets"].values()})


def check_vintage(record, receipts, captured, cutoff):
    urls=asset_keys(record)
    if set(urls)!=set(receipts):
        raise ValueError("Availability receipt does not cover the exact native inputs")
    matched=sum(urlsplit(a).path in captured for a in urls)
    if "remote_asset_opens" in record and matched!=record["remote_asset_opens"]:
        raise ValueError("Captured ETags do not cover all source opens in the original native run")
    for url in urls:
        meta=receipts[url]
        if meta.get("status")!=200 or not meta.get("modified") or not meta.get("etag"):
            raise ValueError(f"Unavailable object-vintage evidence for {url}")
        path=urlsplit(url).path
        if path in captured and meta["etag"]!=captured[path]:
            raise ValueError("Source ETag differs from the captured native read")
        if parsedate_to_datetime(meta["modified"])>cutoff:
            raise ValueError("Optical object was modified after the declared map availability")
    if any(urlsplit(a).path not in captured for a in urls if a.endswith("/SCL.tif")):
        raise ValueError("A scene lacks its original cloud-mask object identity")
    for scene in record["sources"]:
        if utc(scene["generation"])>cutoff or utc(scene["acquisition"])>=cutoff:
            raise ValueError("An optical scene exceeds the approved map-vintage cutoff")


def acquire_metadata(config):
    scope(config)
    tile=ROOT/config["tile"]
    check=validate_tile(PILOT,tile)
    record=read_json(tile/"record.json")
    captured=read_json(VERSIONS)
    def head(url):
        start=perf_counter()
        try:
            response=requests.head(url,timeout=18)
            return url,dict(status=response.status_code,modified=response.headers.get("Last-Modified"),
                            etag=response.headers.get("ETag"),seconds=perf_counter()-start)
        except requests.RequestException as error:
            return url,dict(status=type(error).__name__,seconds=perf_counter()-start)
    clock=perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        receipts=dict(pool.map(head,asset_keys(record)))
    save(OUT/"availability.json",dict(status="MEASURED",receipts=receipts,head_seconds=perf_counter()-clock,
         cached_validation=check,config_sha256=digest(CONFIG),tile_record_sha256=digest(tile/"record.json"),
         captured_etags_sha256=digest(VERSIONS)))
    grid=record["grid"]
    x,y=grid["transform"][2],grid["transform"][5]
    bbox=transform_bounds(grid["crs"],"EPSG:4326",x,y+grid["transform"][4]*grid["height"],
                          x+grid["transform"][0]*grid["width"],y)
    for lo,hi in config["dynamic_discovery"]:
        start,end=utc(lo),utc(hi)
        if not start<end<utc("2024-01-01T00:00:00Z") or (end-start).days>32:
            raise ValueError("Dynamic inventory query exceeds the approved scope")
        token=lo[:10]
        path=OUT/f"discovery_{token}.json"
        if path.exists():
            continue
        clock=perf_counter()
        try:
            candidates=stac_search(bbox,start,end,max_search_items=60)
            items=[p for p in candidates if start<=utc(p["properties"]["datetime"])<end]
            save(path,dict(status="MEASURED",start=lo,end=hi,items=items,seconds=perf_counter()-clock,
                           unique_acquisitions=len({p["properties"]["datetime"] for p in items})))
        except (requests.RequestException,ValueError,RuntimeError) as error:
            save(path,dict(status="FAILED",start=lo,end=hi,error=type(error).__name__,seconds=perf_counter()-clock))
    check_vintage(record,receipts,captured,utc(config["frozen_map_usable_from"]))


def spatial_groups(shape, config):
    _, column=np.indices(shape)
    left=np.isin(column,config["left_fit_columns"])
    right=np.isin(column,config["right_fit_columns"])
    if (left&right).any() or not left.any() or not right.any() or max(config["left_fit_columns"])+1>=min(config["right_fit_columns"]):
        raise ValueError("Spatial corrections require disjoint strips and a buffer")
    return left,right


def spatial_fit(residual, fields, train_strip, prediction_strip, penalty):
    eligible=np.isfinite(residual)&train_strip[None]
    locations=np.nonzero(eligible)[1:]
    design=np.column_stack((np.ones(eligible.sum()),fields[:,*locations].T))
    errors=residual[eligible].astype(np.float64)
    weights=probe(design.T@design,design.T@errors,penalty)
    return weights[0]+fields[:,prediction_strip].T@weights[1:]


def replay(data,hist,anchors,cal,fold,j,config,records):
    product=PRODUCTS[j]
    lead=config["lead_days"]
    fit=utc(fold["outer_fit_cutoff_utc"])
    train=b.issues(data,j,lead,fit_cutoff=fit)
    test=b.issues(data,j,lead,after=fit,before=utc(fold["outer_validation_end_exclusive_utc"]))
    climatology=b.seasonal(data["gas"][:,j],cal,b.train_labels(data,j,fit),read_json(EVAL/"B0.json"))
    ty=data["gas"][test,j]
    y=data["gas"][train,j]
    tau=float(records["B2"]["tau_days"])
    def baseline(picks):
        climate,_,damped=b.anchor_predictions(climatology,hist[:,j],anchors[:,j],picks,lead,tau)
        return dict(B0=climate,B2=damped)
    fit_controls,test_controls=baseline(train),baseline(test)
    if product=="SO2":
        args=(data,hist,anchors,cal)
        X=b.design(*args,train,lead,j,fit_controls["B2"])
        Y=b.design(*args,test,lead,j,test_controls["B2"])
        ridge=read_json(EVAL/"B3.json")
        estim,model=b.supervised_predict("B3",X,Y,ridge,float(records["B3"]["ridge_alpha"]),
                                         test_controls["B2"],return_model=True)
        test_controls["B3"]=estim
        fit_controls["B3"]=np.full_like(y,np.nan)
        fit_controls["B3"][X[3]]=fit_controls["B2"][X[3]]+model.predict(X[0].astype(np.float64))
    for reference in config["controls"][product]:
        if reference!="state_bias":
            replay_check(records[reference],ty,test_controls[reference])
            continue
        bias=(y-fit_controls["B2"])[np.isfinite(y)].astype(np.float64).mean()
        test_controls[reference]=test_controls["B2"]+np.float32(bias)
        archived=next(r for r in csv_rows(ROOT/"V3A_RESIDUAL_RESULTS.csv")
                      if r["fold"]==fold["id"] and r["product"]=="NO2" and r["horizon_days"]=="5"
                      and r["method"]=="bias_only" and r["reference"]=="B2")
        replay_check(dict(archived,method=reference),ty,test_controls[reference])
    return train,test,y,ty,fit_controls[config["anchors"][product]],test_controls


def case(data,hist,anchors,cal,fold,j,config,protocol,fields,record):
    product=PRODUCTS[j]
    scores=csv_rows(EVAL/fold["id"]/"baseline_results.csv")
    records={r["method"]:r for r in scores if r["product"]==product and r["horizon_days"]=="5"}
    train,test,y,ty,fit_base,controls=replay(data,hist,anchors,cal,fold,j,config,records)
    row,col=record["parent_offset"]
    h,w=fields.shape[1:]
    tile=(slice(None),slice(row,row+h),slice(col,col+w))
    eligible=np.array([date>=utc(config["frozen_map_usable_from"]) for date in data["dates"]])
    start=perf_counter()
    left,right=spatial_groups((h,w),config)
    valid=np.isfinite(ty[tile])&(left|right)[None]
    if not eligible[test].all() or not valid.any():
        raise ValueError("Scored optical observation falls outside its verified availability")
    residual=(y[tile]-fit_base[tile])[eligible[train]]
    if residual.shape[0]<protocol["minimum_fit_origins"]:
        raise ValueError("Too few optical-eligible training issues")
    map_controls={k:v[tile] for k,v in controls.items()}
    anchor=map_controls[config["anchors"][product]]
    for name,predictors in (("local_bias",fields[:0]),("geometry",fields[:2]),("geometry_optical",fields)):
        correction=np.full((h,w),np.nan)
        for source,target in ((left,right),(right,left)):
            correction[target]=spatial_fit(residual,predictors,source,target,config["ridge_penalty_per_cell"])
        map_controls[name]=anchor+correction
    rows=[]
    own_mask=hashlib.sha256(valid.tobytes()).hexdigest()
    for method in ("local_bias","geometry","geometry_optical"):
        refs=[*config["controls"][product],*(("geometry","local_bias") if method=="geometry_optical" else ())]
        for ref in refs:
            pred,base=map_controls[method],map_controls[ref]
            metrics=b.finite_metrics(ty[tile],pred,(base,)*3,valid)
            bounds=b.paired_interval(ty[tile],pred,base,valid,test,5,protocol)
            rows.append(dict(status="MEASURED",fold=fold["id"],product=product,horizon_days=5,method=method,reference=ref,
                fit_origins=int(eligible[train].sum()),origins=metrics["origins"],valid_observations=metrics["valid_observations"],
                rmse=metrics["rmse"],mae=metrics["mae"],r2=metrics["r2"],skill=metrics["skill_climatology"],
                ci_lo=bounds.get("ci_damped_skill_lo"),ci_hi=bounds.get("ci_damped_skill_hi"),
                uncertainty=bounds["uncertainty_status"],mask_sha256=own_mask,
                issue_sha256=hashlib.sha256(test.tobytes()).hexdigest(),seconds=perf_counter()-start))
    return rows


def run(config):
    scope(config)
    tile=ROOT/config["tile"]
    evidence=read_json(OUT/"availability.json")
    record=read_json(tile/"record.json")
    validate_tile(PILOT,tile)
    if (record["parent_offset"]!=config["tile_origin"] or evidence["tile_record_sha256"]!=digest(tile/"record.json")
            or evidence["config_sha256"]!=digest(CONFIG) or evidence["captured_etags_sha256"]!=digest(VERSIONS)):
        raise ValueError("Optical availability proof or tile seal changed")
    check_vintage(record,evidence["receipts"],read_json(VERSIONS),utc(config["frozen_map_usable_from"]))
    with np.load(tile/"arrays.npz",allow_pickle=False) as arrays:
        bands=arrays["values"][[record["fields"].index(i) for i in config["optical_features"]]]
    if not np.isfinite(bands).all():
        raise ValueError("The frozen tile is missing the prespecified optical covariates")
    fields=np.concatenate((np.indices(bands.shape[1:]),bands)).astype(np.float64)
    protocol=read_json(PROTOCOL)
    data,protected=prechecks(read_json(GAS_CONFIG),protocol)
    for path in (ROOT/"V3A_RESIDUAL_RESULTS.csv",ROOT/"V3A_NEURAL_DECISION.md",tile/"record.json",
                 tile/"arrays.npz",tile/"support.npz",VERSIONS):
        protected[path]=digest(path)
    seal=dict(config_sha256=digest(CONFIG),source_sha256=digest(Path(__file__)),availability_sha256=digest(OUT/"availability.json"),
              inputs={str(p.relative_to(ROOT)):h for p,h in protected.items()})
    path=OUT/"seal.json"
    if path.exists() and read_json(path)!=seal:
        raise ValueError("Optical experiment resume inputs changed")
    save(path,seal)
    atomic(OUT/CONFIG.name,CONFIG.read_text(encoding="utf-8"))
    atomic(OUT/Path(__file__).name,Path(__file__).read_text(encoding="utf-8"))
    hist,anchors=histories(data)
    cal=b.calendar(data["dates"])
    rows=[]
    clock=perf_counter()
    for fold in protocol["folds"]:
        if fold["id"] not in config["folds"]:
            continue
        for j,product in enumerate(PRODUCTS):
            dest=OUT/"cases"/f"{fold['id']}_{product}.json"
            data_rows=read_json(dest) if dest.exists() else case(data,hist,anchors,cal,fold,j,config,protocol,fields,record)
            save(dest,data_rows)
            rows.extend(data_rows)
    verify_seals(protected)
    csv_write(OUT/"V3B_ABLATION_RESULTS.csv",rows,list(rows[0]))
    save(OUT/"run_receipt.json",dict(status="MEASURED",comparisons=len(rows),cases=6,verified_input_rows=len(data["rows"]),
         scoring_seconds=perf_counter()-clock,preserved_seals=len(protected),development_2024_access=False,
         final_access=False,neural_fit=False,results_sha256=digest(OUT/"V3B_ABLATION_RESULTS.csv")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("metadata","run"))
    config=read_json(CONFIG)
    OUT.mkdir(parents=True,exist_ok=True)
    (acquire_metadata if parser.parse_args().stage=="metadata" else run)(config)
