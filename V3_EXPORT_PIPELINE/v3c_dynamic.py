"""Resume metadata-approved native optical panels on the original cold-profile footprint."""

import argparse
from datetime import timedelta
import hashlib
from time import perf_counter

import numpy as np
import rasterio
from rasterio import Affine

from airq_s2_earthsearch.assets import WindowCache, select_items, source_assets
from airq_s2_earthsearch.native import FIELDS, Geometry, NATIVE_BANDS, compose
from airq_s2_earthsearch.pipeline import Grid
from . import v3a_baselines as b
from .contract import ROOT, PRODUCTS, digest, read_json, utc
from .s2_native import area_scene, save_npz, memory_monitor, IO_OPTIONS
from .v3a_dataset import histories
from .v3a_residual import CONFIG as GAS_CONFIG, PROTOCOL, prechecks, probe, verify_seals
from .v3c_predictability import CONFIG, OUT, controls, save
from .v3c_source_screen import header, old_object, scene_proof

PANEL=OUT/"optical_panel_config.json"


def selected_headers(proof,issue):
    return {band:next(item for item in (attempts if isinstance(attempts,list) else [attempts])
                      if old_object(item,issue)) for band,attempts in proof["attempts"].items()}


def panel_plan():
    cfg=read_json(PANEL)
    base=read_json(CONFIG)
    opt=base["dynamic_optical"]
    receipt=read_json(OUT/"source_screen.json")
    if receipt["config_sha256"]!=digest(CONFIG) or receipt["optics_gate"]!="OPENING_ISSUES_VERIFIED":
        raise ValueError("The optical metadata prerequisite was not verified")
    out=OUT/"dynamic_plan.json"
    if out.exists():
        stored=read_json(out)
        if stored["panel_config_sha256"]!=digest(PANEL) or stored["experiment_config_sha256"]!=digest(CONFIG):
            raise ValueError("Dynamic metadata plan belongs to another experiment")
        return stored
    t=perf_counter()
    groups={}
    gap=timedelta(days=opt["lag_days"])
    width=timedelta(days=opt["lookback_days"])
    failures=[]
    for summary in receipt["optical"]:
        year=summary["year"]
        start=utc(summary["first"])
        issues=[start+timedelta(days=5*i) for i in range(summary["issues"])]
        search=OUT/f"optical_inventory_{year}.json"
        inventory=read_json(search)["items"]
        proof_map={r["id"]:r for r in read_json(ROOT/summary["first_issue_proof"])}
        selected={}
        ledger={}
        for issue in issues:
            eligible=[k for k,s in selected.items() if issue-gap-width<=utc(s["item"]["properties"]["datetime"])<issue-gap]
            if not eligible and len(selected)<cfg["scene_limit_per_year"]:
                candidates=select_items(inventory,issue-gap-width,issue-gap,issue)[0]
                for item in reversed(candidates):
                    key=item["id"]
                    proof=proof_map.get(key)
                    if proof is None:
                        proof_path=OUT/"optical_asset_proofs"/f"{key}.json"
                        if proof_path.exists():
                            proof=read_json(proof_path)
                        else:
                            proof=scene_proof(item,issue,OUT/"optical_product_metadata")
                            save(proof_path,proof)
                        proof_map[key]=proof
                    if proof["available"]:
                        selected[key]=dict(item=item,headers=selected_headers(proof,issue),first_use=issue.isoformat())
                        eligible=[key]
                        break
            ledger[issue.isoformat()]=eligible
            if not eligible:
                failures.append(dict(year=year,issue=issue.isoformat(),reason="No pinned historically available selection in scene budget"))
        groups[str(year)]=dict(ledger=ledger,selected=selected,inventory_sha256=digest(search))
        print(f"{year}: {len(selected)} distinct selected scenes; {sum(bool(v) for v in ledger.values())} supported issues",flush=True)
    result=dict(status="READY" if not failures else "NOT_READY",groups=groups,failures=failures,
                panel_config_sha256=digest(PANEL),experiment_config_sha256=digest(CONFIG),seconds=perf_counter()-t)
    save(out,result)
    return result


def get_grid(spec,cfg):
    row,col=cfg["tile_origin"]
    h,w=cfg["tile_shape"]
    return Grid(spec["crs"],Affine(*spec["transform"])@Affine.translation(col,row),w,h)


def support_audit(plan,cfg):
    """Evaluate only committed scene checkpoints, leaving unobserved panels explicit."""
    optical=[FIELDS.index(k) for k in cfg["native_features"]]
    records={}
    coverage=[]
    for year,scope in plan["groups"].items():
        accepted=set()
        completed=set()
        for key,pin in scope["selected"].items():
            file=OUT/"dynamic_scenes"/f"{key}.npz"
            marker=file.with_suffix(".json")
            if not marker.is_file():
                continue
            rec=read_json(marker)
            if not file.is_file() or rec["sha256"]!=digest(file) or rec["headers"]!=pin["headers"]:
                raise ValueError("Native scene support checkpoint is invalid")
            records[key]=rec
            completed.add(key)
            with np.load(file,allow_pickle=False) as data:
                valid=np.isfinite(data["value"])
                if not np.array_equal(valid.sum(axis=(1,2)),rec["valid_counts"]):
                    raise ValueError("Scene validity differs from its checkpoint")
                if valid[optical].all(axis=0).any():
                    accepted.add(key)
        coverage.append(dict(year=year,scheduled=len(scope["ledger"]),completed_scenes=len(completed),
                             planned_scenes=len(scope["selected"]),accepted_acquisitions=len(accepted),
                             supported=sum(any(scene in accepted for scene in ids) for ids in scope["ledger"].values()),
                             complete=len(completed)==len(scope["selected"])))
    return coverage,list(records.values())


def record_early_stop(plan,cfg,start):
    panels,records=support_audit(plan,cfg)
    training=panels[0]
    failed=training["complete"] and (training["supported"]<cfg["minimum_supported_issues_per_panel"] or
                                   training["accepted_acquisitions"]<cfg["minimum_distinct_accepted_acquisitions_per_panel"])
    if not failed:
        return False
    reason="Completed 2021 training panel failed prespecified clear native optical support. Further validation acquisition is unnecessary for this panel design."
    save(OUT/"dynamic_native_receipt.json",dict(status="STOPPED_TRAINING_SUPPORT",scene_count=len(records),
        total_scene_seconds=sum(r["seconds"] for r in records),seconds_this_invocation=perf_counter()-start,
        remote_native_opens=sum(r["remote_native_opens"] for r in records),
        cache_bytes=sum(f.stat().st_size for f in (OUT/"dynamic_native_cache").glob("*") if f.is_file()),
        peak_working_set_bytes=None,plan_sha256=digest(OUT/"dynamic_plan.json"),coverage=panels))
    save(OUT/"dynamic_evaluation.json",dict(status="NOT RUN",reason=reason,coverage=panels,rows=[]))
    print(reason,flush=True)
    return True


def compiles():
    start=perf_counter()
    plan=panel_plan()
    if plan["status"]!="READY":
        print("Temporal panel stopped at the source-vintage gate.",flush=True)
        return
    cfg=read_json(PANEL)
    if record_early_stop(plan,cfg,start):
        return
    gas=read_json(ROOT/"V3A_DATASET_VERSION.json")
    structure=gas["grid"]
    features=ROOT/"V3_FEATURE_SCHEMA.json"
    settings=read_json(features)["support"]
    grid=get_grid(structure,cfg)
    h,w=cfg["tile_shape"]
    reference=ROOT/"experiments/V3B_OPTICAL_20261125/cold"
    fixed=read_json(reference/"record.json")
    if fixed["grid"]!=grid.metadata() or digest(reference/"support.npz")!=fixed["support_sha256"]:
        raise ValueError("Dynamic panel grid differs from the validated cold footprint")
    with np.load(reference/"support.npz",allow_pickle=False) as file:
        domain=file["domain"]
    if domain.shape!=(h,w) or not domain.all():
        raise ValueError("The prespecified dynamic panel is not wholly in domain")
    policy=dict(minimum_clear_cell_fraction=settings["minimum_band_area_fraction_per_granule"],
                scl_classes=settings["clear_scl_classes"])
    geometry=Geometry(grid,domain)
    clock=memory_monitor()
    output=OUT/"dynamic_scenes"
    output.mkdir(parents=True,exist_ok=True)
    store=WindowCache(OUT/"dynamic_native_cache",grid)
    accounting=[]
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.jp2",
                      GDAL_HTTP_MAX_RETRY="1",GDAL_HTTP_CONNECTTIMEOUT="10",GDAL_HTTP_MULTIRANGE="SERIAL",
                      GDAL_CACHEMAX=64*1024*1024,**IO_OPTIONS["bounded"]):
        for scope in plan["groups"].values():
            for key,pinned in scope["selected"].items():
                path=output/f"{key}.npz"
                meta=path.with_suffix(".json")
                if path.exists() and meta.exists():
                    old=read_json(meta)
                    if old["sha256"]!=digest(path) or old["headers"]!=pinned["headers"]:
                        raise ValueError("Native optical checkpoint changed")
                    accounting.append(old)
                    continue
                item,hdr=pinned["item"],pinned["headers"]
                safe=item["properties"]["s2:product_uri"]
                asset=source_assets(item,("SCL",*NATIVE_BANDS),OUT/"optical_product_metadata")
                for band,current in hdr.items():
                    asset[band]["href"]=current["url"]
                    asset[band]["historical_object_etag"]=current["etag"]
                    asset[band]["historical_object_modified"]=current["modified"]
                t=perf_counter()
                n,hits=store.opens,store.hits
                values,coverage,clear,observed=area_scene(store,asset,safe,geometry,policy)
                # Compare object identity after acquisition as well as at preflight.
                for band,current in hdr.items():
                    fresh=header(current["url"])
                    if any(fresh.get(k)!=current.get(k) for k in ("status","etag","modified")):
                        raise ValueError(f"Optical object changed during native reads: {key}/{band}")
                save_npz(path,value=values,coverage=coverage,clear=clear,observed=observed)
                out=dict(id=key,sha256=digest(path),headers=hdr,assets=asset,seconds=perf_counter()-t,
                         remote_native_opens=store.opens-n,cache_hits=store.hits-hits,
                         valid_counts=np.isfinite(values).sum(axis=(1,2)).tolist())
                save(meta,out)
                accounting.append(out)
                print(f"Verified native optical scene {key}",flush=True)
            if record_early_stop(plan,cfg,start):
                return
    save(OUT/"dynamic_native_receipt.json",dict(status="MEASURED",scene_count=len(accounting),
         total_scene_seconds=sum(x["seconds"] for x in accounting),seconds_this_invocation=perf_counter()-start,
         remote_native_opens=sum(x["remote_native_opens"] for x in accounting),
         cache_bytes=sum(f.stat().st_size for f in (OUT/"dynamic_native_cache").glob("*") if f.is_file()),
         peak_working_set_bytes=clock(),plan_sha256=digest(OUT/"dynamic_plan.json")))


def model():
    plan=panel_plan()
    cfg=read_json(PANEL)
    receipt=read_json(OUT/"dynamic_native_receipt.json")
    if receipt["plan_sha256"]!=digest(OUT/"dynamic_plan.json"):
        raise ValueError("Native panel does not match its metadata plan")
    result=OUT/"dynamic_evaluation.json"
    if result.exists():
        return read_json(result)
    start=perf_counter()
    shape=tuple(cfg["tile_shape"])
    domain=np.ones(shape,bool)
    names=[FIELDS.index(k) for k in cfg["native_features"]]
    panels,coverage={},[]
    for year,scope in plan["groups"].items():
        observed=set()
        issue_data={}
        for issue,ids in scope["ledger"].items():
            values,support=[],[]
            for key in ids:
                p=OUT/"dynamic_scenes"/f"{key}.npz"
                meta=read_json(p.with_suffix(".json"))
                if digest(p)!=meta["sha256"] or meta["headers"]!=scope["selected"][key]["headers"]:
                    raise ValueError("Corrupt scene in model stage")
                with np.load(p,allow_pickle=False) as f:
                    v,c=f["value"],f["coverage"]
                if np.isfinite(v[names]).any():
                    observed.add(key)
                values.append(v)
                support.append(c)
            merged,_=compose(values,support,domain,candidates=len(ids))
            issue_data[utc(issue)]=merged["values"][names]
        measured=sum(np.isfinite(x).any() for x in issue_data.values())
        coverage.append(dict(year=year,scheduled=len(issue_data),supported=measured,accepted_acquisitions=len(observed)))
        panels[year]=issue_data
    reasons=[r for r in coverage if r["supported"]<cfg["minimum_supported_issues_per_panel"] or
             r["accepted_acquisitions"]<cfg["minimum_distinct_accepted_acquisitions_per_panel"]]
    if reasons:
        outcome=dict(status="NOT RUN",reason="Insufficient measured optical support",coverage=coverage,rows=[])
        save(result,outcome)
        return outcome
    protocol=read_json(PROTOCOL)
    data,seals=prechecks(read_json(GAS_CONFIG),protocol)
    history,anchors=histories(data)
    cal=b.calendar(data["dates"])
    row,col=cfg["tile_origin"]
    height,width=shape
    crop=(slice(None),slice(row,row+height),slice(col,col+width))
    rows=[]
    for fold in protocol["folds"][:2]:
        year=fold["outer_fit_cutoff_utc"][:4]
        cutoff=utc(fold["outer_fit_cutoff_utc"])
        for j,p in enumerate(PRODUCTS):
            clim=b.seasonal(data["gas"][:,j],cal,b.train_labels(data,j,cutoff),read_json(ROOT/"V3A_BASELINE_CONFIGS/B0.json"))
            train,test,y,ty,fit,controls_at,refs,anchor=controls(data,history,anchors,cal,clim,fold,j,5)
            fit_lookup=panels["2021"]
            test_lookup=panels[year]
            tr=[i for i,k in enumerate(train) if data["dates"][k] in fit_lookup]
            te=[i for i,k in enumerate(test) if data["dates"][k] in test_lookup]
            if len(te)!=24 or not np.all(np.diff(test[te])==1):
                raise ValueError("Dynamic forecast evaluation does not match 24 consecutive frozen origins")
            fit_dates=[data["dates"][train[i]] for i in tr]
            obs_dates=[data["dates"][test[i]] for i in te]
            fit_opt=np.stack([fit_lookup[d] for d in fit_dates])
            obs_opt=np.stack([test_lookup[d] for d in obs_dates])
            fit_residual=(y-fit)[crop][tr]
            truth=ty[crop][te]
            valid=np.isfinite(truth)
            train_mask=np.isfinite(fit_residual)
            if train_mask.sum()<cfg["minimum_training_cell_issues"]:
                continue
            optical_train_support=train_mask&np.isfinite(fit_opt).all(axis=1)
            if optical_train_support.sum()<cfg["minimum_training_cell_issues"]:
                continue
            climatology=np.divide(np.nansum(fit_opt,axis=0),np.isfinite(fit_opt).sum(axis=0),
                                  out=np.full(fit_opt.shape[1:],np.nan),where=np.isfinite(fit_opt).sum(axis=0)>0)
            def design(opt,indices,mask,method):
                season=np.broadcast_to(cal[indices,1:3,None,None],(len(indices),2,*shape))
                cell=np.broadcast_to(np.indices(shape)[1],(len(indices),1,*shape))
                covariates=[np.ones(mask.shape)[mask],*np.moveaxis(np.concatenate([cell,season],axis=1),1,0)[:,mask]]
                if method!="local_seasonal":
                    anomalies=np.moveaxis(opt-climatology,1,0)[:,mask]
                    covariates.extend(~np.isfinite(anomalies))
                    if method=="dynamic_optical":
                        covariates.extend(np.nan_to_num(anomalies))
                return np.column_stack(covariates)
            tile_controls={k:v[crop][te] for k,v in controls_at.items()}
            for method in cfg["arms"]:
                X=design(fit_opt,train[tr],train_mask,method)
                Y=design(obs_opt,test[te],valid,method)
                coef=probe(X.T@X,X.T@fit_residual[train_mask],cfg["ridge_penalty_per_cell"])
                pred=np.full(truth.shape,np.nan)
                pred[valid]=tile_controls[anchor][valid]+Y@coef
                for ref in [*refs,*({"local_seasonal":[],"optical_support_only":["local_seasonal"],
                                      "dynamic_optical":["local_seasonal","optical_support_only"]}[method])]:
                    control=tile_controls[ref]
                    stats=b.finite_metrics(truth,pred,(control,)*3,valid)
                    bound=b.paired_interval(truth,pred,control,valid,test[te],cfg["block_days"],protocol)
                    rows.append(dict(status="MEASURED",fold=fold["id"],product=p,horizon_days=5,method=method,reference=ref,anchor=anchor,
                        fit_origins=len(tr),origins=stats["origins"],valid_observations=stats["valid_observations"],
                        mae=stats["mae"],rmse=stats["rmse"],r2=stats["r2"],skill=stats["skill_climatology"],
                        lo=bound.get("ci_damped_skill_lo"),hi=bound.get("ci_damped_skill_hi"),uncertainty=bound["uncertainty_status"],
                        mask_sha256=hashlib.sha256(valid.tobytes()).hexdigest(),issue_sha256=hashlib.sha256(test[te].tobytes()).hexdigest()))
                tile_controls[method]=pred
    verify_seals(seals)
    outcome=dict(status="MEASURED" if rows else "NOT RUN",coverage=coverage,rows=rows,seconds=perf_counter()-start)
    save(result,outcome)
    return outcome


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("plan","compile","evaluate"))
    name=parser.parse_args().stage
    {"plan":panel_plan,"compile":compiles,"evaluate":model}[name]()
