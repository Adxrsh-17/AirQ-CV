"""Resumable, role-separated independent acquisition, inference and scoring."""

import argparse
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from . import v3a_baselines as b
from .contract import HERE, PRODUCTS, digest, read_json, utc, z
from .covariates import windows as predictor_windows
from .final_confirmation import primary_result
from .final_fit import coverage_interval
from .final_forecast import METHOD_ID, WX_FIELDS, Issue, open_issue, write_arrays
from .independent_plan import CONFIG, FIVE, LEADS, RUN, ee_ingest, frozen, schedule, target_window
from .remote import initialize
from .v3a import export_row
from .v3a_dataset import csv_write, weather_lookup
from .v3e_source import save
from .verify import verify_product

CONTROLS = ("B0","B1","B2")


def planned(first,cfg):
    issues,targets,history=schedule(first)
    def gas(start,end,product):
        return dict(kind="s5p",product=product,start=z(start),end=z(end),issue="",
                    directory=f"s5p/{start.date()}/{product}")
    predictors=[gas(lo,lo+FIVE,p) for lo in history for p in PRODUCTS]
    for issue in issues:
        lo,hi=predictor_windows(issue,cfg)[1]
        predictors.append(dict(kind="weather",product="weather",start=z(lo),end=z(hi),issue=z(issue),
                               directory=f"weather/{issue.date()}"))
    return issues,predictors,[gas(lo,hi,p) for lo,hi in targets for p in PRODUCTS]


def require_authorization(config,role,approval_path,checksum):
    """Run before resolving or reading any predictor or target payload."""
    if config["readiness"]!="ELIGIBLE_FOR_ROLE_AUTHORIZATION":
        raise PermissionError("The source-vintage readiness gate is closed")
    if not approval_path.is_file():
        raise PermissionError(f"An explicit {role} authorization receipt is required")
    auth=read_json(approval_path)
    if (auth.get("role"),auth.get("run_config_sha256"),auth.get("first_issue"),
            auth.get("target_end_exclusive"),auth.get("explicitly_authorized")) != (
            role,checksum,config["first_issue"],config["target_end_exclusive"],True) or not auth.get("authorization_reference"):
        raise PermissionError("Authorization does not bind the exact role, cohort and configuration")
    if role=="target" and not auth.get("registration_reference"):
        raise PermissionError("Target authorization requires the externally timestamped registration")
    return auth


class ImageWithVintage:
    def __init__(self,image,versions):
        self.image=image
        self.versions=versions

    def __getattr__(self,name):
        return getattr(self.image,name)

    def __call__(self,obj,*args,**kwargs):
        if isinstance(obj,str):
            if obj not in self.versions:
                raise ValueError("Current catalogue image is outside the sealed version inventory")
            return self.image(obj,self.versions[obj])
        return self.image(obj,*args,**kwargs)


class PinnedProvider:
    def __init__(self,ee,versions):
        self.ee=ee
        self.Image=ImageWithVintage(ee.Image,versions)
        if hasattr(ee,"ImageCollection"):
            self.ImageCollection=CollectionWithVintage(ee.ImageCollection,self.Image)

    def __getattr__(self,name):
        return getattr(self.ee,name)


class CollectionWithVintage:
    def __init__(self,collection,image):
        self.collection=collection
        self.image=image

    def __getattr__(self,name):
        return getattr(self.collection,name)

    def __call__(self,collection):
        prefix=collection+"/"
        if not self.image.versions or any(not name.startswith(prefix) for name in self.image.versions):
            raise ValueError("Unapproved collection for the pinned contributor inventory")
        return self.collection.fromImages([self.image(name) for name in self.image.versions])


def source_inventory(ledger,row):
    if row["kind"]=="weather":
        return ledger["weather"][row["issue"]]
    return ledger["gas"][row["product"]][row["start"]]


def verify_versions(receipt,versions):
    observed={r["asset_id"]:r["properties"].get("system:version") for r in receipt["source_records"]}
    if observed!=versions:
        raise ValueError("Contributor roster or pinned version differs from the metadata freeze")


def seal_role(folder,config_hash,rows):
    path=folder/"plan.json"
    plan=dict(independent_spec_sha256=config_hash,planned=rows)
    if path.exists() and read_json(path)!=plan:
        raise ValueError("Resumption plan differs from the frozen role")
    if not path.exists():
        save(path,plan)


@contextmanager
def mutex(folder):
    import msvcrt
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"worker.lock").open("a+b") as stream:
        stream.seek(0)
        msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)


def acquire(ee,workspace,rows,ledger,cfg,boundary,grid,domain,native,batch):
    finished=0
    with mutex(workspace):
        for row in rows:
            entry=source_inventory(ledger,row)
            versions=entry.get("sources",{})
            if not versions or (row["kind"]=="weather" and not entry["eligible"]):
                raise ValueError("Missing eligible source versions in this role")
            def check(parent,item,result):
                rec=read_json(parent/item["directory"]/"record.json")
                verify_versions(rec,versions)
                if row["kind"]=="weather" and rec["grid"]!=native:
                    raise ValueError("Native ERA5 grid drift")
                if not result["n_valid_cells"]:
                    raise ValueError("A preregistered observation map has zero support")
            receipt=workspace/row["directory"]/"record.json"
            if receipt.exists():
                check(workspace,row,verify_product(workspace,row,cfg,grid,domain))
                continue
            if finished>=batch:
                break
            status=export_row(PinnedProvider(ee,versions),workspace,cfg,boundary,grid,domain,row,
                              workload="airq-independent-sealed",check_extra=check)
            if status!="MEASURED":
                raise RuntimeError(f"Batch stopped at {row['directory']} with {status}")
            finished+=1
    return finished


def prediction_seal(path,issues,checksum):
    sealed=read_json(path/"prediction_index.json")
    if sealed["run_config_sha256"]!=checksum or list(sealed["forecasts"])!=[z(i) for i in issues]:
        raise ValueError("Prediction index does not cover the exact frozen cohort")
    for i in issues:
        stamp=z(i)
        out=path/i.date().isoformat()
        row=read_json(out/"forecast.json")
        if (row["issue"]!=stamp or row["run_config_sha256"]!=checksum or
                digest(out/"forecast.json")!=sealed["forecasts"][stamp] or digest(out/"maps.npz")!=row["maps_sha256"] or
                digest(out/"inputs.npz")!=row["inputs_sha256"] or digest(out/"issue.json")!=row["issue_sha256"]):
            raise ValueError("A sealed prediction changed")
    return digest(path/"prediction_index.json")


def publish_prediction(path,issue,model,checksum):
    folder=path/issue.time.date().isoformat()
    receipt=folder/"forecast.json"
    arrays=dict(history=issue.history,ages=issue.ages,released=issue.released)
    if issue.weather is not None:
        arrays["weather"]=issue.weather
    if receipt.exists():
        record=read_json(receipt)
        if (record["run_config_sha256"],record["issue"],record["maps_sha256"],record["inputs_sha256"],record["issue_sha256"])!=(
                checksum,z(issue.time),digest(folder/"maps.npz"),digest(folder/"inputs.npz"),digest(folder/"issue.json")):
            raise ValueError("Resumed forecast differs from its immutable receipt")
        with np.load(folder/"inputs.npz",allow_pickle=False) as previous:
            if set(previous.files)!=set(arrays) or any(
                    not np.array_equal(previous[name],data,equal_nan=True) for name,data in arrays.items()):
                raise ValueError("Reconstructed issue inputs differ from the sealed snapshot")
        times=read_json(folder/"issue.json")
        if (times["weather_end"],times["weather_released"])!=(
                z(issue.weather_end) if issue.weather_end else None,z(issue.weather_released) if issue.weather_released else None):
            raise ValueError("Reconstructed weather timing differs from the sealed snapshot")
        return digest(receipt)
    maps=model.predict(issue,controls=True)
    write_arrays(folder/"inputs.npz",arrays)
    save(folder/"issue.json",dict(issue=z(issue.time),weather_end=z(issue.weather_end) if issue.weather_end else None,
                                weather_released=z(issue.weather_released) if issue.weather_released else None))
    write_arrays(folder/"maps.npz",maps)
    save(receipt,dict(issue=z(issue.time),run_config_sha256=checksum,maps_sha256=digest(folder/"maps.npz"),
                      inputs_sha256=digest(folder/"inputs.npz"),issue_sha256=digest(folder/"issue.json")))
    return digest(receipt)


def load_role(rows,ledger,folder,cfg,grid,domain):
    for row in rows:
        root=folder/row["directory"]
        verify_product(folder,row,cfg,grid,domain)
        record=read_json(root/"record.json")
        verify_versions(record,source_inventory(ledger,row)["sources"])
        with np.load(root/"arrays.npz",allow_pickle=False) as data:
            yield row,record,{k:data[k] for k in ("values","valid","contributor_count")}


def gas_inputs(seed,gas,weather,issues,shape,lookup):
    """Advance the immutable initial state only with fully delivered gas windows."""
    if seed.time!=issues[0]:
        raise ValueError("As-of seed must be for the first issue")
    latest=np.where(seed.ages>=0,int(seed.time.timestamp())//86400-seed.ages,-1)
    gas_map=seed.history.copy()
    release=seed.released.copy()
    ordered=sorted(gas,key=lambda r:(r[0],r[1],r[2]))
    pointer=0
    for issue in issues:
        while pointer<len(ordered) and ordered[pointer][0]<=issue:
            ready,day,j,value=ordered[pointer]
            where=(day>latest[j])&np.isfinite(value)
            latest[j][where]=day
            gas_map[j][where]=value[where]
            # Ceil fractional publication times before converting to Unix seconds.
            release[j][where]=int(np.ceil(ready.timestamp()))
            pointer+=1
        w,end,delivery=weather[issue]
        if w.shape!=shape or not np.isfinite(w[:,lookup[0],lookup[1]]).all() or delivery>issue:
            raise ValueError("Common-mask ERA5 support failed on a preregistered issue")
        ages=np.where(latest>=0,int(issue.timestamp())//86400-latest,-1).astype(np.int32)
        yield Issue(issue,gas_map.copy(),ages,release.copy(),w,end,delivery)


def predict(model,bundle,issues,predictor_rows,ledger,cfg,grid,domain,work,checksum):
    seed,meta=open_issue(work/"initial_state",bundle)
    if meta["source_mode"]!="external_issue_receipt":
        raise ValueError("Independent initial state requires audited complete historical lineage")
    seed_record=read_json(work/"initial_state/lineage.json")
    if seed_record.get("history_complete_from_cadence_epoch") is not True or seed_record.get("older_pending_assessed") is not True:
        raise ValueError("Earlier and pending gas anchors have not been accounted for")
    # Pending older source rows are part of a separately sealed as-of state supplied by the custodian.
    if seed_record.get("pending_older_windows"):
        raise ValueError("Resolve the separately attested pending history before opening the forecast role")
    items,timing,receipts=[],{},{}
    for row,record,arrays in load_role(predictor_rows,ledger,work/"predictor_inputs",cfg,grid,domain):
        values=arrays["values"]
        receipts[row["directory"]]=digest(work/"predictor_inputs"/row["directory"]/"record.json")
        advertised=source_inventory(ledger,row)
        if row["kind"]=="s5p":
            if advertised["ready_at_utc"]:
                items.append((utc(advertised["ready_at_utc"]),int(utc(row["start"]).timestamp())//86400,
                              PRODUCTS.index(row["product"]),values[0]))
        else:
            issue=utc(row["issue"])
            if record["grid"]!=bundle["weather_grid"] or record["fields"]!=list(WX_FIELDS):
                raise ValueError("Weather field order or grid changed")
            ready=max(advertised["sources"].values())
            timing[issue]=(values,utc(row["end"]),ee_ingest(ready))
    lookup=weather_lookup(grid,bundle["weather_grid"],domain)
    path=work/"predictions"
    digest_by_issue={}
    with mutex(path),threadpool_limits(limits=2):
        for issue in gas_inputs(seed,items,timing,issues,(len(WX_FIELDS),*model.wx_shape),lookup[:,domain]):
            digest_by_issue[z(issue.time)]=publish_prediction(path,issue,model,checksum)
        blob=dict(run_config_sha256=checksum,forecasts=digest_by_issue,initial_lineage_sha256=meta["lineage_sha256"],
                  predictor_metadata_sha256=digest(work/"metadata_inventory.json"),predictor_receipts=receipts)
        target=path/"prediction_index.json"
        if target.exists() and read_json(target)!=blob:
            raise ValueError("Prediction index already exists with different values")
        save(target,blob)


def overlap_check(issues,predictors,targets,ledger,sealed,work):
    """Check the shared source-window keys without opening target values."""
    shared={r["directory"] for r in targets}
    result={}
    for row in predictors:
        key=row["directory"]
        if key in shared:
            entry=source_inventory(ledger,row)
            available=utc(entry["ready_at_utc"]) if entry.get("ready_at_utc") else None
            if available and available<utc(row["end"])+2*FIVE:
                raise ValueError("Predictor-target overlap violates the frozen gas lag")
            result[key]=dict(latest_target_boundary=row["end"],released=entry.get("ready_at_utc"),
                             first_possible_use=next((z(i) for i in issues if available and available<=i),None))
    receipt=dict(prediction_index_sha256=sealed,shared_source_windows=result,target_payloads_read=0)
    path=work/"blinded_overlap.json"
    if path.is_file() and read_json(path)!=receipt:
        raise ValueError("Blinded overlap receipt changed")
    if not path.is_file():
        save(path,receipt)
    return digest(path)


def squared_by_issue(truth,pred,mask):
    return np.square(np.where(mask,truth.astype(np.float64)-pred,0.)).sum(axis=(1,2))


def compare(truth,pred,controls,reference,mask):
    metrics=b.finite_metrics(truth,pred,controls,mask)
    metrics.update(b.pattern_metrics(truth,pred,mask))
    metrics["mean_error"]=float(np.mean((pred.astype(np.float64)-truth)[mask]))
    den=squared_by_issue(truth,reference,mask).sum()
    metrics["primary_skill"]=float(1-squared_by_issue(truth,pred,mask).sum()/den) if den>0 else None
    return metrics


def case(truth,contributors,maps,primary,selected,dates,lead,domain):
    pred,lower,upper,method,control=maps
    target=np.isfinite(truth)&domain
    controls=tuple(control[k] for k in range(len(CONTROLS)))
    reference=controls[CONTROLS.index(primary)]
    if not target.any(axis=(1,2)).all():
        raise ValueError("A locked issue has no valid matched target support")
    if not all(np.isfinite(a[target]).all() for a in (pred,*controls)):
        raise ValueError("Predictions must remain finite on the identical target mask")
    stats=compare(truth,pred,controls,reference,target)
    scores=primary_result(squared_by_issue(truth,pred,target),squared_by_issue(truth,reference,target),
                          np.arange(len(dates)),lead,identical_predictions=np.array_equal(pred[target],reference[target]))
    band=target&np.isfinite(lower)&np.isfinite(upper)
    inside=band&(truth>=lower)&(truth<=upper)
    quant=inside.sum(axis=(1,2))
    denom=band.sum(axis=(1,2))
    available=int(denom.sum())
    if available:
        band_coverage=float(quant.sum()/available)
        band_lo,band_hi=coverage_interval(quant,denom,np.arange(len(dates)),lead,
                                            {"bootstrap_minimum_nominal_blocks":4,"bootstrap_seed":2023,"bootstrap_draws":9999})
        mean_width=float(np.mean((upper-lower)[band]))
        band_status="PASS" if band_coverage>=.85 else "FAIL"
    else:
        band_coverage=band_lo=band_hi=mean_width=None
        band_status="INCONCLUSIVE"
    mid=[i+timedelta(days=lead-2.5) for i in dates]
    strata={}
    for y in sorted({d.year for d in mid}):
        strata[f"year_{y}"]=np.asarray([d.year==y for d in mid])[:,None,None]
    for key,months in (("DJF",(12,1,2)),("MAM",(3,4,5)),("JJA",(6,7,8)),("SON",(9,10,11))):
        strata[f"season_{key}"]=np.asarray([d.month in months for d in mid])[:,None,None]
    rows,cols=np.indices(domain.shape)
    r,c=np.median(rows[domain]),np.median(cols[domain])
    for lat,south in (("N",rows<=r),("S",rows>r)):
        for lon,west in (("W",cols<=c),("E",cols>c)):
            strata[f"region_{lat}{lon}"]=south&west
    strata.update(single_orbit=contributors==1,multiple_orbits=contributors>=2,
                  selected_method=method==METHOD_ID[selected],fallback=method!=METHOD_ID[selected])
    detail=[]
    for tag,membership in strata.items():
        use=target&membership
        if use.any():
            n_band=int((band&use).sum())
            detail.append(dict(slice=tag,**compare(truth,pred,controls,reference,use),
                            band_cells=n_band,band_coverage=float((inside&use).sum()/n_band) if n_band else None))
    descriptive={name:compare(truth,arr,controls,reference,target) for name,arr in zip(CONTROLS,controls,strict=True)}
    return dict(metrics=stats,primary=scores,band=dict(status=band_status,coverage=band_coverage,coverage_lo=band_lo,
                coverage_hi=band_hi,mean_width=mean_width,available_cells=available),strata=detail,controls=descriptive)


def score(model,issues,target_rows,ledger,cfg,grid,domain,work,checksum,sealed):
    start=perf_counter()
    done=work/"evaluation/completed.json"
    if done.exists():
        raise ValueError("Independent evaluation is already sealed")
    target_root=work/"targets"
    target_receipts={row["directory"]:digest(target_root/row["directory"]/"record.json") for row in target_rows}
    index=work/"evaluation/target_index.json"
    binding=dict(run_config_sha256=checksum,prediction_index_sha256=sealed,targets=target_receipts)
    if index.exists() and read_json(index)!=binding:
        raise ValueError("Target receipts changed across an independent scoring resumption")
    if not index.exists():
        save(index,binding)
    target_hash=digest(index)
    columns={}
    for row,_record,arrays in load_role(target_rows,ledger,target_root,cfg,grid,domain):
        columns[row["product"],row["start"]]=(arrays["values"][0],arrays["contributor_count"][0])
    outputs=[]
    for issue in issues:
        with np.load(work/"predictions"/issue.date().isoformat()/"maps.npz",allow_pickle=False) as values:
            outputs.append([values[k] for k in ("prediction","lower","upper","method_code","controls_b0_b1_b2")])
    info=read_json(CONFIG)
    cases=[]
    for j,p in enumerate(PRODUCTS):
        for k,h in enumerate(LEADS):
            target=[columns[p,z(target_window(i,h)[0])] for i in issues]
            y,n=map(np.stack,zip(*target))
            maps=[np.stack([a[l][j,k] if l<4 else a[l][:,j,k] for a in outputs]) for l in range(5)]
            maps[-1]=np.moveaxis(maps[-1],0,1)
            mode=model.config["selection"][p][str(h)]
            reference=info["primary_references"][p][str(h)]
            label=work/"evaluation/cases"/f"{p}_{h:03d}.json"
            if label.exists():
                result=read_json(label)
                if (result["run_config_sha256"],result["prediction_index_sha256"],result["target_index_sha256"])!=(checksum,sealed,target_hash):
                    raise ValueError("Resumed scoring case belongs to a different run")
            else:
                result=dict(product=p,horizon_days=h,selected=mode,reference=reference,run_config_sha256=checksum,
                            prediction_index_sha256=sealed,target_index_sha256=target_hash,**case(y,n,maps,reference,mode,issues,h,domain))
                save(label,result)
            cases.append(result)
    rows=[dict(product=r["product"],horizon_days=r["horizon_days"],method=r["selected"],reference=r["reference"],
               **r["metrics"],primary_status=r["primary"]["status"],lower=r["primary"].get("lo"),upper=r["primary"].get("hi"),
               band_status=r["band"]["status"],band_coverage=r["band"]["coverage"]) for r in cases]
    csv_write(work/"evaluation/results.csv",rows,list(rows[0]))
    point="PASS" if all(r["primary_status"] in ("PASS","EQUALITY") for r in rows) else (
          "FAIL" if any(r["primary_status"]=="FAIL" for r in rows) else "INCONCLUSIVE")
    bands="PASS" if all(r["band_status"]=="PASS" for r in rows) else (
          "FAIL" if any(r["band_status"]=="FAIL" for r in rows) else "INCONCLUSIVE")
    save(done,dict(point_status=point,uncertainty_status=bands,run_config_sha256=checksum,prediction_index_sha256=sealed,
                   target_index_sha256=target_hash,completed_at_utc=z(datetime.now(UTC)),scoring_seconds=perf_counter()-start,
                   results_sha256=digest(work/"evaluation/results.csv")))


def main(action,batch):
    info=read_json(CONFIG)
    checksum=digest(CONFIG)
    is_target=action in ("acquire_targets","score")
    role="target" if is_target else "predictor"
    if action!="plan":
        auth=require_authorization(info,role,RUN/f"authorized_{role}.json",checksum)
    for name,expected in info["implementation_sha256"].items():
        if digest(HERE/name)!=expected:
            raise ValueError(f"Independent workflow digest changed for {name}")
    model,bundle,protected,base,cfg,boundary,grid,domain=frozen()
    if (digest(RUN/"metadata_inventory.json")!=info["metadata_inventory_sha256"] or
            digest(RUN/"metadata_audit.json")!=info["metadata_audit_sha256"]):
        raise ValueError("Source metadata differs from the frozen specification")
    issues,predictor_rows,target_rows=planned(utc(info["first_issue"]),cfg)
    if [z(i) for i in issues]!=info["issue_origins"] or target_rows[-1]["end"]!=info["target_end_exclusive"]:
        raise ValueError("Run dates differ from the frozen chronology")
    ledger=read_json(RUN/"metadata_inventory.json")
    if action=="plan":
        joins={z(i):{str(h):[z(t) for t in target_window(i,h)] for h in LEADS} for i in issues}
        save(RUN/"planned_roles.json",dict(run_config_sha256=checksum,predictors=predictor_rows,targets=target_rows,joins=joins,
                                         target_payloads_authorized=False))
        print("Role manifests prepared. Source and authorization gates remain enforced.")
        return
    assessment=read_json(RUN/"metadata_audit.json")
    if (info["first_issue"] not in assessment["metadata_gate_starts"] or
            any(not ledger["weather"][z(i)]["eligible"] for i in issues)):
        raise PermissionError("Authenticated full-cohort source readiness is absent")
    if is_target:
        sealed=prediction_seal(RUN/"predictions",issues,checksum)
        if auth.get("prediction_index_sha256")!=sealed:
            raise PermissionError("Target authorization must bind the sealed prediction index")
        if auth.get("blinded_overlap_sha256")!=overlap_check(issues,predictor_rows,target_rows,ledger,sealed,RUN):
            raise PermissionError("Target authorization must bind the blinded overlap receipt")
    if action in ("acquire_predictors","acquire_targets"):
        rows=target_rows if is_target else predictor_rows
        folder=RUN/("targets" if is_target else "predictor_inputs")
        seal_role(folder,checksum,rows)
        ee=initialize(base["project"])
        ee.data.setMaxRetries(0)
        print(acquire(ee,folder,rows,ledger,cfg,boundary,grid,domain,bundle["weather_grid"],batch))
    elif action=="predict":
        predict(model,bundle,issues,predictor_rows,ledger,cfg,grid,domain,RUN,checksum)
        sealed=prediction_seal(RUN/"predictions",issues,checksum)
        overlap_check(issues,predictor_rows,target_rows,ledger,sealed,RUN)
    else:
        with mutex(RUN/"evaluation"):
            score(model,issues,target_rows,ledger,cfg,grid,domain,RUN,checksum,sealed)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","acquire_predictors","predict","acquire_targets","score"))
    parser.add_argument("--batch",type=int,choices=range(1,25),default=16)
    args=parser.parse_args()
    main(args.action,args.batch)
