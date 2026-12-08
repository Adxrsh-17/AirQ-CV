"""Training-only diagnostics and matched causal history experiments."""

from datetime import timedelta
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import v3a_baselines as b
from .contract import ROOT, PRODUCTS, digest, read_json, utc
from .v3a_dataset import atomic, csv_write, histories
from .v3a_multiyear_baselines import csv_rows
from .v3a_residual import CONFIG as GAS_CONFIG, EVAL, PROTOCOL, prechecks, probe, replay_check, vectorize, verify_seals

CONFIG=ROOT/"V3C_EXPERIMENT_CONFIG.json"
OUT=ROOT/"experiments/V3C_PREDICTABILITY_20261125"
ARMS=("bias","latest","long","weighted","quality","nonlinear")


def save(path,obj):
    atomic(path,json.dumps(obj,indent=2,allow_nan=False))


def available_history(data,j,i,span):
    return np.array([k for k in range(max(0,i-span),i) if (k,j) in data["ready"]
                     and data["ready"][k,j]<=data["dates"][i]],dtype=np.int64)


def pooled_history(x,counts,cap):
    valid=np.isfinite(x)
    values=np.where(valid,x,0)
    effective=np.where(valid,np.minimum(counts,cap),0)
    n=valid.sum(axis=0)
    total=effective.sum(axis=0)
    def average(numerator,denominator):
        return np.divide(numerator,denominator,out=np.full(n.shape,np.nan,np.float32),where=denominator>0)
    return average(values.sum(axis=0),n),average((values*effective).sum(axis=0),total),n


def feature_maps(data,j,climate,hist,anchors,span,cap,sigma):
    y=data["gas"][:,j]
    rows,cols=np.indices(y.shape[1:])
    result=[]
    for i in range(len(y)):
        chosen=available_history(data,j,i,span)
        plain,weighted,support=pooled_history(y[chosen]-climate[chosen],data["counts"][chosen,j],cap)
        idx=anchors[i,j]
        age=np.where(idx>=0,(i-idx)*5,np.nan)
        latest=np.where(idx>=0,hist[i,j]-climate[np.maximum(idx,0),rows,cols],np.nan)
        count=np.where(idx>=0,data["counts"][np.maximum(idx,0),j,rows,cols],np.nan)
        bounded=np.clip(weighted/sigma,-4,4)
        # Reuse the exact same base predictors in the two smoothing variants.
        result.append(np.stack([latest,age,plain,weighted,count,support,latest-weighted,
                                bounded*np.abs(bounded),bounded*np.minimum(support,4)/4]).astype(np.float32))
    return np.stack(result)


def design(x,mask):
    return np.column_stack((np.ones(mask.sum()),vectorize(x,mask)))


def arm_columns():
    features={"bias":[],"latest":[0,1],"long":[0,1,2],"weighted":[0,1,3],
              "quality":[0,1,3,4,5,6],"nonlinear":[0,1,3,4,5,6,7,8]}
    return {name:np.array([0,*[k+1 for k in ids],*[k+10 for k in ids]]) for name,ids in features.items()}


def coherence(data,j,labels,climate,lags):
    y=data["gas"][:,j]-climate
    counts=data["counts"][:,j]
    label_set=set(labels)
    summaries=[]
    for days in lags:
        stride=days//5
        picks=np.array([k for k in labels if k-stride in label_set],dtype=np.int64)
        a,c=y[picks-stride],y[picks]
        left,right=counts[picks-stride],counts[picks]
        common=np.isfinite(a)&np.isfinite(c)
        for name,subset in (("all",common),("one_orbit_both",common&(left==1)&(right==1)),
                            ("three_plus_both",common&(left>=3)&(right>=3))):
            x,z=a[subset].astype(np.float64),c[subset].astype(np.float64)
            if x.size<2 or np.std(x)==0 or np.std(z)==0:
                continue
            summaries.append(dict(lag_days=days,support=name,pairs=x.size,anomaly_r=float(np.corrcoef(x,z)[0,1]),
                semivariance=float(np.mean((z-x)**2)/2),normalized_semivariance=float(np.mean((z-x)**2)/(np.var(x)+np.var(z)))))
    return summaries


def availability(data,j,anchors,issues):
    """A metadata-only ceiling for fresher inputs. No forecasts use this relaxed cutoff."""
    shape=data["domain"].shape
    latest=np.full(shape,-1,np.int16)
    by_issue={}
    for row in data["rows"]:
        if row["product"]==PRODUCTS[j] and row.get("known_processing_orbits")==row.get("eligible_sources") and row.get("latest_l3_processing_utc"):
            by_issue[utc(row["start_utc"])]=utc(row["latest_l3_processing_utc"])
    releases=sorted((max(date+timedelta(days=5),by_issue[date]),k) for k,date in enumerate(data["dates"]) if date in by_issue)
    n=fresher=pointer=0
    ages=[]
    for i in issues:
        issue=data["dates"][i]
        while pointer<len(releases) and releases[pointer][0]<=issue:
            k=releases[pointer][1]
            take=np.isfinite(data["gas"][k,j])&(latest<k)
            latest[take]=k
            pointer+=1
        baseline=anchors[i,j]
        domain=data["domain"]
        fresher+=int(((latest>baseline)&domain).sum())
        n+=int(domain.sum())
        ages.append(((i-baseline)*5)[domain&(baseline>=0)])
    values=np.concatenate(ages)
    return dict(training_issue_cells=n,nonmissing_issue_cells=len(values),age_median_days=float(np.median(values)),
                age_p90_days=float(np.quantile(values,.9)),possible_fresher_pct=100*fresher/n,
                composite_metadata_complete=len(by_issue))


def controls(data,hist,anchors,cal,climate,fold,j,lead):
    name=PRODUCTS[j]
    cutoff=utc(fold["outer_fit_cutoff_utc"])
    train=b.issues(data,j,lead,fit_cutoff=cutoff)
    test=b.issues(data,j,lead,after=cutoff,before=utc(fold["outer_validation_end_exclusive_utc"]))
    stride=lead//5-1
    y,ty=(data["gas"][indices+stride,j] for indices in (train,test))
    frozen={r["method"]:r for r in csv_rows(EVAL/fold["id"]/"baseline_results.csv")
            if r["product"]==name and int(r["horizon_days"])==lead}
    def at(indices):
        c,_,d=b.anchor_predictions(climate,hist[:,j],anchors[:,j],indices,lead,float(frozen["B2"]["tau_days"]))
        return dict(B0=c,B2=d)
    fit,val=at(train),at(test)
    refs={"NO2":["B2"],"CO":["B0","B2"],"SO2":["B2","B3"]}[name]
    anchor={"NO2":"B2","CO":"B0" if lead<=15 else "B2","SO2":"B3"}[name]
    if name=="SO2":
        X=b.design(data,hist,anchors,cal,train,lead,j,fit["B2"])
        Y=b.design(data,hist,anchors,cal,test,lead,j,val["B2"])
        val["B3"],model=b.supervised_predict("B3",X,Y,read_json(EVAL/"B3.json"),float(frozen["B3"]["ridge_alpha"]),
                                            val["B2"],return_model=True)
        fit["B3"]=np.full_like(y,np.nan)
        fit["B3"][X[3]]=fit["B2"][X[3]]+model.predict(X[0].astype(np.float64))
    for reference in refs:
        replay_check(frozen[reference],ty,val[reference])
    if name=="NO2" and lead==5:
        offset=np.mean((y-fit["B2"])[np.isfinite(y)],dtype=np.float64)
        val["state_bias"]=val["B2"]+np.float32(offset)
        row=next(r for r in csv_rows(ROOT/"V3A_RESIDUAL_RESULTS.csv") if r["fold"]==fold["id"] and
                 r["product"]==name and r["horizon_days"]=="5" and r["method"]=="bias_only")
        replay_check(dict(row,method="state_bias"),ty,val["state_bias"])
        refs.append("state_bias")
    return train,test,y,ty,fit[anchor],val,refs,anchor


def score_case(data,hist,anchors,cal,climate,features,fold,j,lead,protocol,cfg):
    start=perf_counter()
    train,test,y,ty,fit,val,refs,anchor=controls(data,hist,anchors,cal,climate,fold,j,lead)
    gram=np.zeros((19,19))
    rhs=np.zeros(19)
    for k,i in enumerate(train):
        mask=np.isfinite(y[k])
        m=design(features[i],mask)
        gram+=m.T@m
        rhs+=m.T@(y[k]-fit[k])[mask]
    columns=arm_columns()
    weights={name:probe(gram[np.ix_(col,col)],rhs[col],cfg["ridge_penalty_per_cell"]) for name,col in columns.items()}
    valid=np.isfinite(ty)
    pred={name:np.full(ty.shape,np.nan,np.float32) for name in ARMS}
    for k,i in enumerate(test):
        mask=valid[k]
        m=design(features[i],mask)
        for name,col in columns.items():
            pred[name][k][mask]=val[anchor][k][mask]+m[:,col]@weights[name]
    nested={"bias":None,"latest":"bias","long":"latest","weighted":"long","quality":"weighted","nonlinear":"quality"}
    results=[]
    for method,p in pred.items():
        controls_to_score=refs if method=="bias" else [*refs,"bias",nested[method]]
        for ref in dict.fromkeys(controls_to_score):
            r=val[ref] if ref in val else pred[ref]
            metrics=b.finite_metrics(ty,p,(r,)*3,valid)
            bounds=b.paired_interval(ty,p,r,valid,test,lead,protocol)
            results.append(dict(status="MEASURED",fold=fold["id"],product=PRODUCTS[j],horizon_days=lead,method=method,
                reference=ref,anchor=anchor,fit_origins=len(train),origins=metrics["origins"],
                valid_observations=metrics["valid_observations"],mae=metrics["mae"],rmse=metrics["rmse"],r2=metrics["r2"],
                skill=metrics["skill_climatology"],lo=bounds.get("ci_damped_skill_lo"),hi=bounds.get("ci_damped_skill_hi"),
                uncertainty=bounds["uncertainty_status"],issue_sha256=hashlib.sha256(test.tobytes()).hexdigest(),
                mask_sha256=hashlib.sha256(valid.tobytes()).hexdigest()))
    stride=lead//5-1
    def describe(picks,values,forecast):
        target_counts=data["counts"][picks+stride,j]
        anomaly=values-climate[picks+stride]
        rows=[]
        for label,mask in (("all",np.isfinite(values)),("one_orbit",target_counts==1),("three_plus",target_counts>=3)):
            if mask.any():
                residual=(values-forecast)[mask].astype(np.float64)
                rows.append(dict(support=label,n=int(mask.sum()),anomaly_mean=float(np.mean(anomaly[mask],dtype=np.float64)),
                                 anomaly_sd=float(np.std(anomaly[mask],dtype=np.float64)),
                                 baseline_rmse=float(np.sqrt(np.mean(residual**2)))))
        return rows
    return dict(rows=results,seconds=perf_counter()-start,distribution=dict(
        fold=fold["id"],product=PRODUCTS[j],horizon_days=lead,anchor=anchor,
        training=describe(train,y,fit),validation=describe(test,ty,val[anchor])))


def run():
    start=perf_counter()
    config,protocol=read_json(CONFIG),read_json(PROTOCOL)
    if (config["folds"]!=["fold_2022","fold_2023"] or any(config[k] for k in
                ("development_2024_access","final_access","neural_training")) or
            not set(config["horizons_days"])<=set(protocol["horizons_days"])):
        raise ValueError("V3C scope changed")
    data,protected=prechecks(read_json(GAS_CONFIG),protocol)
    registry=read_json(ROOT/"V3A_EXPERIMENT_REGISTRY.json")
    for file,key in (("V3A_RESIDUAL_RESULTS.csv","residual_analysis"),("V3B_ABLATION_RESULTS.csv","v3b_optical")):
        path=ROOT/file
        protected[path]=registry[key]["results_sha256"]
    for file in ("V3A_NEURAL_DECISION.md","V3B_RESEARCH_DECISION.md"):
        path=ROOT/file
        protected[path]=digest(path)
    verify_seals(protected)
    seal=dict(config_sha256=digest(CONFIG),source_sha256=digest(Path(__file__)),
              inputs={str(k.relative_to(ROOT)):v for k,v in protected.items()})
    if (OUT/"input_seal.json").exists() and read_json(OUT/"input_seal.json")!=seal:
        raise ValueError("Existing run has different inputs")
    save(OUT/"input_seal.json",seal)
    atomic(OUT/CONFIG.name,CONFIG.read_text(encoding="utf-8"))
    atomic(OUT/Path(__file__).name,Path(__file__).read_text(encoding="utf-8"))
    hist,anchors=histories(data)
    cal=b.calendar(data["dates"])
    rows,diagnostics,distributions=[],[],[]
    seconds=0
    for fold in protocol["folds"]:
        if fold["id"] not in config["folds"]:
            continue
        cutoff=utc(fold["outer_fit_cutoff_utc"])
        for j,name in enumerate(PRODUCTS):
            ids=b.train_labels(data,j,cutoff)
            climate=b.seasonal(data["gas"][:,j],cal,ids,read_json(EVAL/"B0.json"))
            issue=b.issues(data,j,5,fit_cutoff=cutoff)
            diagnostics.append(dict(fold=fold["id"],product=name,availability=availability(data,j,anchors,issue),
                 coherence=coherence(data,j,ids,climate,config["coherence_lags_days"])))
            sigma=float(np.nanstd(data["gas"][ids,j]-climate[ids]))
            features=feature_maps(data,j,climate,hist,anchors,config["history_days"]//5,config["contributors_cap"],sigma)
            for lead in config["horizons_days"]:
                path=OUT/"cases"/f"{fold['id']}_{name}_{lead}.json"
                if path.exists():
                    case=read_json(path)
                else:
                    case=score_case(data,hist,anchors,cal,climate,features,fold,j,lead,protocol,config)
                    save(path,case)
                    print(f"{fold['id']} {name} {lead}d",flush=True)
                rows.extend(case["rows"])
                distributions.append(case["distribution"])
                seconds+=case["seconds"]
    verify_seals(protected)
    save(OUT/"training_diagnostics.json",diagnostics)
    save(OUT/"support_distribution.json",distributions)
    csv_write(OUT/"predictions_scored.csv",rows,list(rows[0]))
    audit=dict(status="MEASURED",verified_rows=len(data["rows"]),case_seconds=seconds,wall_seconds=perf_counter()-start,
               masks_frozen=True,development_2024_access=False,final_access=False,neural_training=False,
               predecessor_seals=len(protected),results_sha256=digest(OUT/"predictions_scored.csv"))
    save(OUT/"run_receipt.json",audit)
    save(OUT/"outputs/metrics/data_audit.json",audit)
    atomic(OUT/"outputs/logs/data_audit.md",f"# Scoped V3C audit\n\nVerified {len(data['rows'])} pre-2024 product rows against the frozen archive.\n")


if __name__=="__main__":
    run()
