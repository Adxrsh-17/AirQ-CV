"""Fit low-cost residual probes on the sealed pre-2024 V3A support."""

import hashlib
import json
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import uniform_filter

from . import v3a_baselines as b
from .contract import ROOT, PRODUCTS, digest, read_json, utc
from .v3a_dataset import atomic, csv_write, histories, read_archive
from .v3a_multiyear import RUN, location, preflight
from .v3a_multiyear_baselines import csv_rows
from .v3a_lineage_recovery import SLOT, verify_resolution

CONFIG = ROOT/"V3A_RESIDUAL_EXPERIMENT_CONFIG.json"
PROTOCOL = ROOT/"V3A_EVALUATION_PROTOCOL.json"
EVAL = RUN/"evaluation"
OUT = ROOT/"experiments/V3A_RESIDUAL_20261125"


def scoped_rows(rows, cutoff):
    gas=[row for row in rows if row["kind"]=="s5p" and utc(row["end"])<=cutoff]
    issues={row["start"] for row in gas}
    return [*gas,*(row for row in rows if row["kind"]=="weather" and row["issue"] in issues)]


def nearby(values, radius):
    present=np.isfinite(values)
    width=2*radius+1
    support=uniform_filter(present.astype(np.float64),size=width,mode="constant")*width**2-present
    total=uniform_filter(np.where(present,values,0).astype(np.float64),size=width,mode="constant")*width**2-np.nan_to_num(values)
    count=np.rint(support)
    return np.divide(total,count,out=np.full_like(total,np.nan),where=count>0), count/(width**2-1)


def groups(data, hist, anchors, climates, i, j, config):
    lat,lon=data["lookup"]
    rows,cols=np.indices(data["domain"].shape)
    current=anchors[i]
    anomaly=np.where(current>=0,hist[i]-climates[np.maximum(current,0),np.arange(3)[:,None,None],rows,cols],np.nan)
    old=max(0,i-config["history_gap_days"]//5)
    prior=anchors[old,j]
    old_anomaly=hist[old,j]-climates[np.maximum(prior,0),j,rows,cols]
    delta=np.where((current[j]>prior)&(prior>=0),anomaly[j]-old_anomaly,np.nan)
    age=np.where(current>=0,(i-current)*5,np.nan)
    spatial, support=nearby(anomaly[j],config["spatial_radius_cells"])
    cross=[k for k in range(len(PRODUCTS)) if k!=j]
    return {
        "own_history":np.stack((anomaly[j],age[j],delta)),
        "spatial":np.stack((spatial,support)),
        "cross_pollutant":np.concatenate((anomaly[cross],age[cross])),
        "weather":data["weather"][i][:,lat,lon],
    }


def vectorize(group, mask):
    values=group[:,mask].T
    finite=np.isfinite(values)
    return np.column_stack((np.where(finite,values,0),~finite))


def coordinates(groups_at_issue, mask):
    blocks=[vectorize(block,mask) for block in groups_at_issue.values()]
    offsets=np.cumsum([1,*[block.shape[1] for block in blocks]])
    arms={name:np.r_[0,np.arange(a,z)] for name,a,z in zip(groups_at_issue,offsets[:-1],offsets[1:],strict=True)}
    design=np.column_stack((np.ones(mask.sum()),*blocks))
    arms["all"]=np.arange(design.shape[1])
    arms["bias_only"]=np.array([0])
    return design,arms


def probe(gram, rhs, penalty):
    n=gram[0,0]
    if len(rhs)==1:
        return rhs/n
    mean=gram[0,1:]/n
    covariance=gram[1:,1:]/n-np.outer(mean,mean)
    scale=np.sqrt(np.maximum(covariance.diagonal(),0))
    scale[scale==0]=1
    center=rhs[0]/n
    cross=(rhs[1:]/n-mean*center)/scale
    weights=np.linalg.solve(covariance/np.outer(scale,scale)+penalty*np.eye(len(scale)),cross)/scale
    return np.r_[center-mean@weights,weights]


def prechecks(config, protocol):
    if (config["folds"]!=["fold_2022","fold_2023"] or any(config[k] for k in
            ("development_2024_access","final_access","sentinel2","neural_fit")) or
            config["payload_end_exclusive"]!="2024-01-01T00:00:00Z"
            or list(config["horizons"])!=protocol["horizons_days"]):
        raise ValueError("Residual experiment scope changed")
    context=preflight()
    plan,cfg,geometry,grid,domain=context
    ver=read_json(ROOT/"V3A_DATASET_VERSION.json")
    registry=read_json(ROOT/"V3A_EXPERIMENT_REGISTRY.json")
    protected={RUN/"plan.json":ver["plan_sha256"],ROOT/"V3A_MULTYEAR_DATASET_MANIFEST.csv":ver["manifest_sha256"],
               RUN/"verified/quality.json":ver["audit_sha256"],PROTOCOL:registry["eval_protocol_sha256"],
               ROOT/"V3A_BASELINE_RESULTS_MULTYEAR.csv":registry["statistical"]["results_sha256"]}
    # The combined result is hashed as an opaque file. Only permitted fold rows are read as metrics.
    for name in config["folds"]:
        folder=EVAL/name
        receipt=read_json(folder/"completed.json")
        if receipt["archive_plan_sha256"]!=ver["plan_sha256"] or receipt["protocol_sha256"]!=digest(PROTOCOL):
            raise ValueError(f"Benchmark provenance mismatch for {name}")
        protected[folder/"baseline_results.csv"]=receipt["results_sha256"]
        protected[folder/"completed.json"]=digest(folder/"completed.json")
        for path, checksum in read_json(folder/"baseline_run.json")["config_sha256"].items():
            protected[EVAL/path]=checksum
    for filename in ("V1_TRAINING_REPORT.md","V1_METRICS.csv","V2_TARGET_AUDIT.md"):
        path=ROOT/"AirQ_CV_Optimization"/filename
        protected[path]=digest(path)
    for path in (ROOT/"s2_earthsearch/airq_s2_earthsearch/pipeline.py",
                 RUN/"delivery_verification.json", EVAL/"v3a_baselines.py", EVAL/"v3a_dataset.py",
                 PROTOCOL, ROOT/"V3A_DATASET_VERSION.json"):
        protected.setdefault(path,digest(path))
    for name in config["folds"]:
        for path in (EVAL/name).glob("*.csv"):
            protected.setdefault(path,digest(path))
    verify_seals(protected)
    selected=scoped_rows(plan["planned"],utc(config["payload_end_exclusive"]))
    selected_slots={r["directory"] for r in selected}
    def permitted(original, row):
        if row["directory"] not in selected_slots:
            raise ValueError("Attempted resolution outside the pre-2024 payload scope")
        return location(original,row)
    scoped=dict(plan,planned=selected)
    repaired=next(r for r in selected if r["directory"]==SLOT)
    verify_resolution(plan,cfg,grid,domain,repaired)
    observed=read_archive(RUN,context=(scoped,cfg,geometry,grid,domain),resolve=permitted,manifest_root=ROOT)
    manifest={(r["product"],r["start_utc"],r["issue_utc"]):r for r in csv_rows(ROOT/"V3A_MULTYEAR_DATASET_MANIFEST.csv")}
    for row in observed["rows"]:
        saved=manifest[row["product"],row["start_utc"],row["issue_utc"]]
        if row["status"]!="MEASURED" or any(row[k]!=saved[k] for k in ("receipt_sha256","array_sha256")):
            raise ValueError(f"Authorized {row['product']} row {row['start_utc']} failed validation or manifest seal: {row.get('detail','checksum')}")
    return observed,protected


def verify_seals(protected):
    for path,checksum in protected.items():
        if digest(path)!=checksum:
            raise ValueError(f"Seal changed: {path}")


def replay_check(saved, targets, control):
    mask=np.isfinite(targets)
    if not np.array_equal(np.isfinite(control)[mask],np.ones(mask.sum(),bool)):
        raise ValueError("Control has invalid predictions on common support")
    rmse=b.finite_metrics(targets,control,(control,)*3,mask)["rmse"]
    if (mask.sum()!=int(saved["valid_observations"]) or mask.any(axis=(1,2)).sum()!=int(saved["origins"])
            or not np.isclose(rmse,float(saved["rmse"]),rtol=2e-6,atol=1e-12)):
        raise ValueError(f"Frozen {saved['method']} scores fail to reproduce")


def evaluate_case(data, hist, anchors, climates, calendar, j, lead, fold, saved, config, protocol, configs):
    product=PRODUCTS[j]
    cutoff=utc(fold["outer_fit_cutoff_utc"])
    train=b.issues(data,j,lead,fit_cutoff=cutoff)
    test=b.issues(data,j,lead,after=cutoff,before=utc(fold["outer_validation_end_exclusive_utc"]))
    if any(len(train)!=int(row["fit_origins"]) for row in saved.values() if row["method"] in ("B0","B2","B3")):
        raise ValueError("Fitting origins differ from the frozen benchmark")
    stride=lead//5-1
    ty=data["gas"][test+stride,j]
    y=data["gas"][train+stride,j]
    valid=np.isfinite(ty)
    tau=float(saved["B2"]["tau_days"])
    def anchors_at(picks):
        base,_,damped=b.anchor_predictions(climates[:,j],hist[:,j],anchors[:,j],picks,lead,tau)
        return dict(B0=base,B2=damped)
    fit, validation=anchors_at(train),anchors_at(test)
    co_replay=product=="CO" and lead in config["co_b4_replay_days"]
    if product=="SO2" or co_replay:
        training_design=b.design(data,hist,anchors,calendar,train,lead,j,fit["B2"])
        eval_design=b.design(data,hist,anchors,calendar,test,lead,j,validation["B2"])
        if product=="SO2":
            alpha=float(saved["B3"]["ridge_alpha"])
            validation["B3"],model=b.supervised_predict("B3",training_design,eval_design,configs["B3"],alpha,
                                                      validation["B2"],return_model=True)
            fit["B3"]=np.full_like(y,np.nan)
            fit["B3"][training_design[3]]=fit["B2"][training_design[3]]+model.predict(training_design[0].astype(np.float64))
        else:
            validation["B4"]=b.supervised_predict("B4",training_design,eval_design,configs["B4"],None,validation["B2"])
            replay_check(saved["B4"],ty,validation["B4"])
        del training_design,eval_design
    references=config["comparison"][product]
    for name in references:
        replay_check(saved[name],ty,validation[name])
    anchor="B3" if product=="SO2" else ("B0" if product=="CO" and lead<=15 else "B2")
    start=perf_counter()
    gram=rhs=None
    for n,i in enumerate(train):
        mask=np.isfinite(y[n])
        matrix,arms=coordinates(groups(data,hist,anchors,climates,i,j,config),mask)
        residual=(y[n]-fit[anchor][n])[mask].astype(np.float64)
        a,v=matrix.T@matrix,matrix.T@residual
        if gram is None:
            gram,rhs=a,v
        else:
            gram+=a
            rhs+=v
    weights={name:probe(gram[np.ix_(cols,cols)],rhs[cols],config["ridge_penalty_per_cell"]) for name,cols in arms.items()}
    corrections={name:np.full_like(ty,np.nan) for name in arms}
    for n,i in enumerate(test):
        matrix,_=coordinates(groups(data,hist,anchors,climates,i,j,config),valid[n])
        for name,cols in arms.items():
            corrections[name][n][valid[n]]=matrix[:,cols]@weights[name]
    header=dict(fold=fold["id"],product=product,horizon_days=lead,anchor=anchor,status="MEASURED",
                fit_origins=len(train),mask_sha256=hashlib.sha256(valid.tobytes()).hexdigest(),
                issue_sha256=hashlib.sha256(test.tobytes()).hexdigest(),runtime_seconds=perf_counter()-start)
    results=[]
    validation["bias_only"]=validation[anchor]+corrections["bias_only"]
    for method, correction in corrections.items():
        prediction=validation[anchor]+correction
        comparators=references if method=="bias_only" else [*references,"bias_only"]
        results.extend(score(header,method,"all",ty,prediction,validation,valid,test,lead,protocol,comparators,correction))
    if co_replay:
        # Same calendar partition across folds. Saved masks remain the primary comparison.
        months=np.array([(data["dates"][i]+timedelta(days=lead-2.5)).month for i in test])
        for name, pred in (("B4_replay",validation["B4"]),("all",validation[anchor]+corrections["all"])):
            if name=="B4_replay":
                results.extend(score(header,name,"all",ty,pred,validation,valid,test,lead,protocol,references,pred-validation[anchor]))
            for season, values in (("DJF",(12,1,2)),("MAM",(3,4,5)),("JJA",(6,7,8)),("SON",(9,10,11))):
                chosen=np.flatnonzero(np.isin(months,values))
                if chosen.size:
                    results.extend(score(header,name,season,ty[chosen],pred[chosen],
                        {key:value[chosen] for key,value in validation.items()},valid[chosen],test[chosen],lead,protocol,references,
                        (pred-validation[anchor])[chosen]))
    return results


def score(header,method,season,y,pred,validation,mask,picks,lead,protocol,references,correction):
    observed=(y-validation[header["anchor"]])[mask].astype(np.float64)
    learned=correction[mask].astype(np.float64)
    correlation=float(np.corrcoef(observed,learned)[0,1]) if observed.size>1 and np.std(observed)>0 and np.std(learned)>0 else None
    for reference in references:
        base=validation[reference]
        stats=b.finite_metrics(y,pred,(base,)*3,mask)
        bounds=b.paired_interval(y,pred,base,mask,picks,lead,protocol)
        yield dict(**{**header,"mask_sha256":hashlib.sha256(mask.tobytes()).hexdigest(),
                      "issue_sha256":hashlib.sha256(picks.tobytes()).hexdigest()},
                   method=method,region="state",season=season,reference=reference,
                   correction_residual_pearson=correlation,mae=stats["mae"],rmse=stats["rmse"],r2=stats["r2"],
                   skill=stats["skill_climatology"],origins=stats["origins"],valid_observations=stats["valid_observations"],
                   ci_lo=bounds.get("ci_damped_skill_lo"),ci_hi=bounds.get("ci_damped_skill_hi"),
                   uncertainty=bounds["uncertainty_status"])


def main():
    config,protocol=read_json(CONFIG),read_json(PROTOCOL)
    OUT.mkdir(parents=True,exist_ok=True)
    data,protected=prechecks(config,protocol)
    seal=dict(source_sha256=digest(Path(__file__)), config_sha256=digest(CONFIG),
              inputs={str(path.relative_to(ROOT)):h for path,h in protected.items()},payload_rows=len(data["rows"]))
    receipt=OUT/"input_seal.json"
    if receipt.exists() and read_json(receipt)!=seal:
        raise ValueError("The existing residual checkpoint belongs to a different source or configuration")
    atomic(receipt,json.dumps(seal,indent=2))
    atomic(OUT/CONFIG.name,CONFIG.read_text(encoding="utf-8"))
    atomic(OUT/Path(__file__).name,Path(__file__).read_text(encoding="utf-8"))
    audit=dict(status="MEASURED",verified_pre2024_rows=len(data["rows"]),grid=data["plan"]["grid"],
               final_access=False,development_2024_payload_access=False,benchmark_config_verified=True)
    atomic(OUT/"outputs/metrics/data_audit.json",json.dumps(audit,indent=2))
    atomic(OUT/"outputs/logs/data_audit.md",f"# Scoped residual data audit\n\nVerified {len(data['rows'])} pre-2024 rows against the pinned manifest and original product verifier.\n")
    hist,anchors=histories(data)
    cal=b.calendar(data["dates"])
    configs={m:read_json(EVAL/f"{m}.json") for m in ("B0","B3","B4")}
    rows=[]
    for fold in protocol["folds"]:
        if fold["id"] not in config["folds"]:
            continue
        saved=csv_rows(EVAL/fold["id"]/"baseline_results.csv")
        cut=utc(fold["outer_fit_cutoff_utc"])
        climates=np.stack([b.seasonal(data["gas"][:,j],cal,b.train_labels(data,j,cut),configs["B0"])
                           for j in range(len(PRODUCTS))],axis=1)
        for j,product in enumerate(PRODUCTS):
            for lead in config["horizons"]:
                path=OUT/"cases"/f"{fold['id']}_{product}_{lead}.json"
                if path.exists():
                    measured=read_json(path)
                else:
                    controls={r["method"]:r for r in saved if r["product"]==product and int(r["horizon_days"])==lead}
                    measured=evaluate_case(data,hist,anchors,climates,cal,j,lead,fold,controls,config,protocol,configs)
                    atomic(path,json.dumps(measured,allow_nan=False))
                    print(f"{fold['id']} {product} {lead}d",flush=True)
                rows.extend(measured)
    verify_seals(protected)
    csv_write(OUT/"V3A_RESIDUAL_RESULTS.csv",rows,list(rows[0]))
    atomic(OUT/"run_receipt.json",json.dumps(dict(status="MEASURED",rows=len(rows),cases=36,
           results_sha256=digest(OUT/"V3A_RESIDUAL_RESULTS.csv"),predecessor_seals_verified=len(protected),
           development_2024_payload_access=False,final_access=False,neural_fit=False),indent=2))


if __name__=="__main__":
    main()
