"""Build, replay and calibrate the final numerical bundle using only pre-2024 data."""

import argparse
from datetime import timedelta
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from . import v3a_baselines as b
from .contract import PRODUCTS, ROOT, digest, read_json, utc
from .final_forecast import CONFIG, EPOCH, METHOD_ID, OUT, WX_FIELDS, Forecast, Issue, open_bundle, write_arrays
from .v3a_dataset import HORIZONS, atomic, csv_write, histories
from .v3a_multiyear_baselines import csv_rows
from .v3a_residual import CONFIG as RESIDUAL, EVAL, PROTOCOL, prechecks, verify_seals
from .v3e_source import save
from .v3f_cams import OUT as V3F


def supported(config):
    if ((config["products"],config["horizons_days"],config["selection_folds"]) !=
            (list(PRODUCTS),list(HORIZONS),["fold_2022","fold_2023"]) or
            any(config[k] for k in ("development_2024_access","final_access","neural_training")) or
            config["fit_cutoff_utc"]!="2024-01-01T00:00:00Z" or
            config["ridge_inner_cutoff_utc"]!="2023-01-01T00:00:00Z"):
        raise ValueError("Final bundle scope differs from the authorized development data")


def source_seal(config):
    supported(config)
    registry = read_json(ROOT/"V3A_EXPERIMENT_REGISTRY.json")
    prior = registry["v3f_cams"]
    sources = {ROOT/p:h for p,h in read_json(V3F/"input_seal.json")["inputs"].items()}
    sources.update({ROOT/"V3F_EXPERIMENT_CONFIG.json":prior["config_sha256"],
                    ROOT/"V3F_EXPERIMENT_RESULTS.csv":prior["results_sha256"],
                    V3F/"coverage.json":prior["coverage_sha256"]})
    for name in ("V3A_NEURAL_DECISION.md","V3B_RESEARCH_DECISION.md","V3C_RESEARCH_DECISION.md",
                 "V3D_RESEARCH_DECISION.md","V3E_RESEARCH_DECISION.md","V3F_RESEARCH_DECISION.md"):
        sources.setdefault(ROOT/name,digest(ROOT/name))
    verify_seals(sources)
    return sources


def freeze_ridge(pipeline):
    imputer,scaler,ridge = (pipeline.named_steps[k] for k in ("simpleimputer","standardscaler","ridge"))
    keep = np.flatnonzero(np.isfinite(imputer.statistics_))
    return dict(ridge_keep=keep,ridge_median=imputer.statistics_[keep],ridge_indicators=imputer.indicator_.features_,
                ridge_mean=scaler.mean_,ridge_scale=scaler.scale_,ridge_weights=ridge.coef_,
                ridge_intercept=np.asarray(ridge.intercept_))


def climate_terms(gas,basis,labels,cfg):
    # Evaluate the existing harmonic fit on the five unit basis vectors to retain its coefficients.
    extended = np.vstack([basis,np.eye(basis.shape[1])])
    placeholder = np.full((basis.shape[1],*gas.shape[1:]),np.nan,gas.dtype)
    outputs = b.seasonal(np.concatenate([gas,placeholder]),extended,labels,cfg)
    return outputs[:len(basis)],outputs[len(basis):]


def choose_alpha(data,hist,anchors,basis,j,cutoff,inner,base_cfg):
    gas = data["gas"][:,j]
    climatology=b.seasonal(gas,basis,b.train_labels(data,j,inner),base_cfg["B0"])
    train=b.issues(data,j,5,fit_cutoff=inner)
    validation=b.issues(data,j,5,after=inner,before=cutoff,fit_cutoff=cutoff)
    if len(train)<3 or len(validation)<2:
        raise ValueError("Insufficient released Ridge inner fitting or validation data")
    tau=b.fit_tau(gas,climatology,hist[:,j],anchors[:,j],train,5,base_cfg["B2"]["tau_days"])
    cb, cv = (b.anchor_predictions(climatology,hist[:,j],anchors[:,j],picks,5,tau)[2] for picks in (train,validation))
    sample=b.design(data,hist,anchors,basis,train,5,j,cb)
    held=b.design(data,hist,anchors,basis,validation,5,j,cv)
    losses={}
    for alpha in base_cfg["B3"]["alphas"]:
        pred=b.supervised_predict("B3",sample,held,base_cfg["B3"],alpha,cv)
        losses[alpha]=float(np.nanmean((pred.astype(np.float64)-held[2])**2))
    return min(losses,key=losses.get),{str(k):v for k,v in losses.items()},len(validation)


def fit_arrays(data,hist,anchors,config,cutoff,old=None):
    basis=b.calendar(data["dates"])
    base_cfg={k:read_json(EVAL/f"{k}.json") for k in ("B0","B2","B3")}
    coefficient, tau = [],np.empty((len(PRODUCTS),len(HORIZONS)),np.float64)
    arrays = dict(domain=data["domain"],lookup=data["lookup"],
                  interval_radii=np.full((len(PRODUCTS),len(HORIZONS)),np.nan,np.float32))
    diagnostics = {}
    for j,product in enumerate(PRODUCTS):
        gas=data["gas"][:,j]
        clim,coeff=climate_terms(gas,basis,b.train_labels(data,j,cutoff),base_cfg["B0"])
        coefficient.append(coeff)
        for k,lead in enumerate(HORIZONS):
            train=b.issues(data,j,lead,fit_cutoff=cutoff)
            if len(train)<3:
                raise ValueError("Insufficient released fitting labels")
            tau[j,k] = (float(old[product,lead,"B2"]["tau_days"]) if old else
                        b.fit_tau(gas,clim,hist[:,j],anchors[:,j],train,lead,base_cfg["B2"]["tau_days"]))
            if config["selection"][product][str(lead)]=="B3":
                if (product,lead)!=("SO2",5):
                    raise ValueError("Undeclared Ridge case")
                if old:
                    alpha=float(old[product,lead,"B3"]["ridge_alpha"])
                else:
                    alpha,losses,n_inner=choose_alpha(data,hist,anchors,basis,j,cutoff,utc(config["ridge_inner_cutoff_utc"]),base_cfg)
                    diagnostics["inner_selection"]=dict(alpha=alpha,mse=losses,origins=n_inner)
                anchor=b.anchor_predictions(clim,hist[:,j],anchors[:,j],train,lead,tau[j,k])[2]
                x,y,*_=b.design(data,hist,anchors,basis,train,lead,j,anchor)
                pipeline=b.learner("B3",base_cfg["B3"],alpha)
                pipeline.fit(x.astype(np.float64),y.astype(np.float64))
                arrays.update(freeze_ridge(pipeline))
                diagnostics["ridge"]=dict(alpha=alpha,fit_origins=len(train),fit_cells=len(y),inputs=x.shape[1])
    arrays.update(climate=np.stack(coefficient),tau=tau)
    return arrays,diagnostics


def state_at(data,hist,anchors,dates_index):
    dates = data["dates"]
    stamp = dates[dates_index]
    gas = hist[dates_index].copy()
    elapsed = np.where(anchors[dates_index]>=0,(dates_index-anchors[dates_index])*5,-1).astype(np.int32)
    released = np.full(gas.shape,-1,np.int64)
    for j in range(len(PRODUCTS)):
        raster = anchors[dates_index,j]
        for anchor in np.unique(raster[raster>=0]):
            ready = max(data["ready"][int(anchor),j],dates[int(anchor)]+timedelta(days=5))
            released[j][raster==anchor] = int(ready.timestamp())
    weather = data["weather"].get(dates_index)
    return Issue(stamp,gas,elapsed,released,weather,stamp-timedelta(days=120) if weather is not None else None,
                 stamp if weather is not None else None)


def coverage_interval(covered,observed,picks,lead,protocol):
    block=max(3,lead//5)
    if len(picks)//block<protocol["bootstrap_minimum_nominal_blocks"] or not np.all(np.diff(picks)==1):
        return (None,None)
    rng=np.random.default_rng(protocol["bootstrap_seed"])
    starts=rng.integers(0,len(picks)-block+1,size=(protocol["bootstrap_draws"],(len(picks)+block-1)//block))
    idx=(starts[...,None]+np.arange(block)).reshape(len(starts),-1)[:,:len(picks)]
    denominator=observed[idx].sum(axis=1)
    if (denominator==0).any():
        return (None,None)
    lo,hi=np.quantile(covered[idx].sum(axis=1)/denominator,[.025,.975])
    return float(lo),float(hi)


def historical_residuals(data,hist,anchors,config,protocol,wx):
    output, replay = {}, []
    for fold in (x for x in protocol["folds"] if x["id"] in config["selection_folds"]):
        name=fold["id"]
        cutoff=utc(fold["outer_fit_cutoff_utc"])
        end=utc(fold["outer_validation_end_exclusive_utc"])
        old={(r["product"],int(r["horizon_days"]),r["method"]):r for r in csv_rows(EVAL/name/"baseline_results.csv")}
        arrays,_=fit_arrays(data,hist,anchors,config,cutoff,old)
        engine=Forecast(arrays,config,cutoff,wx)
        picks={(j,k):b.issues(data,j,lead,after=cutoff,before=end) for j in range(len(PRODUCTS)) for k,lead in enumerate(HORIZONS)}
        # Batch one complete inference per issue; all metric masks remain those of each lead.
        forecasts={}
        for i in sorted({int(i) for group in picks.values() for i in group}):
            prediction=engine.predict(state_at(data,hist,anchors,i))
            forecasts[i]=(prediction["prediction"],prediction["method_code"])
        groups={}
        for (j,k),indices in picks.items():
            lead,product=HORIZONS[k],PRODUCTS[j]
            method=config["selection"][product][str(lead)]
            targets=data["gas"][indices+lead//5-1,j]
            estimate=np.stack([forecasts[int(i)][0][j,k] for i in indices])
            observed=np.isfinite(targets)
            selected=np.stack([forecasts[int(i)][1][j,k]==METHOD_ID[method] for i in indices])
            error=np.where(selected,np.abs(estimate-targets),np.nan)
            score=b.finite_metrics(targets,estimate,(estimate,)*3,observed)
            prior=old[product,lead,method]
            for field in ("mae","rmse","r2"):
                if not np.isclose(score[field],float(prior[field]),rtol=2e-6,atol=1e-7 if field=="r2" else 1e-10):
                    raise ValueError(f"Frozen {name} {product}/{lead} {method} {field} differs")
            if tuple(int(prior[q]) for q in ("origins","valid_observations"))!=tuple(score[q] for q in ("origins","valid_observations")):
                raise ValueError("Benchmark samples changed during replay")
            groups[j,k]=(indices,error)
            replay.append(dict(fold=name,product=product,horizon_days=lead,method=method,mae=score["mae"],
                               rmse=score["rmse"],original_rmse=float(prior["rmse"]),r2=score["r2"],origins=score["origins"],
                               valid_observations=score["valid_observations"],
                               scored_fallback_cells=int((observed&~selected).sum()),
                               mask_sha256=hashlib.sha256(observed.tobytes()).hexdigest()))
        output[name]=groups
        print(f"{name} · {len(groups)} case replays verified",flush=True)
    return output,replay


def calibrate(groups,data,config,protocol):
    radii=np.empty((len(PRODUCTS),len(HORIZONS)),np.float32)
    rows=[]
    quantile=config["uncertainty"]["nominal_cell_coverage"]
    for (j,k),(indices,validation) in groups["fold_2023"].items():
        lead=HORIZONS[k]
        fit=groups["fold_2022"][j,k][1]
        a,v=(x[np.isfinite(x)] for x in (fit,validation))
        radius=float(np.quantile(a,quantile,method="higher"))
        radii[j,k]=np.quantile(np.concatenate((a,v)),quantile,method="higher")
        valid=np.isfinite(validation).sum(axis=(1,2))
        covered=(np.isfinite(validation)&(validation<=radius)).sum(axis=(1,2))
        months=np.array([(data["dates"][i]+timedelta(days=lead-2.5)).month for i in indices])
        seasons={name:np.flatnonzero(np.isin(months,group)) for name,group in (
            ("DJF",(12,1,2)),("MAM",(3,4,5)),("JJA",(6,7,8)),("SON",(9,10,11)))}
        for label,ix in {"all":np.arange(len(indices)),**seasons}.items():
            if not len(ix):
                continue
            lo,hi=coverage_interval(covered[ix],valid[ix],indices[ix],lead,protocol)
            rows.append(dict(product=PRODUCTS[j],horizon_days=lead,season=label,nominal=quantile,
                             coverage=float(covered[ix].sum()/valid[ix].sum()),ci_lo=lo,ci_hi=hi,
                             radius_2022=radius,radius_pool=float(radii[j,k]),origins=len(ix),cells=int(valid[ix].sum())))
    return radii,rows


def fixture(data,hist,anchors,manifest,output):
    path=output/"synthetic_issue"
    index=next(i for i,d in enumerate(data["dates"]) if d.year==2023 and d.month==8)
    old=state_at(data,hist,anchors,index)
    # Shift the vetted values and all relative timings together into a synthetic fixture.
    new=EPOCH+timedelta(days=5*((utc("2027-01-01T00:00:00Z")-EPOCH).days//5+1))
    shift=int((new-old.time).total_seconds())
    arrays=dict(history=old.history,ages=old.ages,released=np.where(old.released>=0,old.released+shift,-1),weather=old.weather)
    write_arrays(path/"inputs.npz",arrays)
    save(path/"issue.json",dict(issue_utc=new.isoformat(),source_mode="synthetic",product_order=list(PRODUCTS),
         weather_order=list(WX_FIELDS),grid_identity=manifest["grid_identity"],units=manifest["units"],
         weather_end=(new-timedelta(days=120)).isoformat(),weather_released=new.isoformat(),
         arrays_sha256=digest(path/"inputs.npz"),source="Permitted archive values and relative availability shifted to a synthetic date."))
    return path


def main(output=OUT):
    config=read_json(CONFIG)
    protected=source_seal(config)
    if (output/"bundle/bundle.json").exists():
        _,metadata=open_bundle(output/"bundle")
        if metadata["config_sha256"]!=digest(CONFIG):
            raise ValueError("Existing final bundle uses a different configuration")
        print("Verified frozen bundle exists. Reuse its numerical and calibration artifacts.",flush=True)
        return
    started=perf_counter()
    protocol=read_json(PROTOCOL)
    data,baseline=prechecks(read_json(RESIDUAL),protocol)
    protected.update(baseline)
    cutoff=utc(config["fit_cutoff_utc"])
    if not all(d+timedelta(days=5)<=cutoff for d in data["dates"]):
        raise ValueError("The scoped archive contains forbidden payload dates")
    wx=next(iter(data["weather"].values())).shape[1:]
    frozen_grid=read_json(ROOT/"V3A_DATASET_VERSION.json")
    meta_grid={key:frozen_grid[key] for key in ("grid","weather_grid")}
    grid_identity=hashlib.sha256(json.dumps(meta_grid,sort_keys=True).encode()+data["domain"].tobytes()).hexdigest()
    hist,anchors=histories(data)
    with threadpool_limits(limits=2):
        residuals,replay=historical_residuals(data,hist,anchors,config,protocol,wx)
        radii,calibration=calibrate(residuals,data,config,protocol)
        arrays,fit=fit_arrays(data,hist,anchors,config,cutoff)
    arrays["interval_radii"]=radii
    bundle=output/"bundle"
    write_arrays(bundle/"model.npz",arrays)
    atomic(bundle/"config.json",CONFIG.read_text(encoding="utf-8"))
    cpu=perf_counter()-started
    manifest=dict(schema=config["schema"],config_sha256=digest(CONFIG),arrays_sha256=digest(bundle/"model.npz"),
                  fit_cutoff=cutoff.isoformat(),weather_shape=list(wx),grid_identity=grid_identity,units=config["units"],
                  grid=meta_grid["grid"],weather_grid=meta_grid["weather_grid"],protocol_sha256=digest(ROOT/config["independent_protocol"]),
                  training_seconds=cpu,fit_diagnostics=fit,issue_mode="offline column forecasting with audited provenance")
    csv_write(output/"benchmark_replay.csv",replay,list(replay[0]))
    csv_write(output/"uncertainty_transfer.csv",calibration,list(calibration[0]))
    save(output/"input_seal.json",dict(inputs={str(path.relative_to(ROOT)):h for path,h in protected.items()},config_sha256=digest(CONFIG)))
    fixture(data,hist,anchors,manifest,output)
    verify_seals(protected)
    save(output/"build_receipt.json",dict(status="MEASURED",archive_rows=len(data["rows"]),replays=len(replay),
         predecessor_seals=len(protected),seconds=perf_counter()-started,development_2024_access=False,
         final_access=False,neural_training=False,replay_sha256=digest(output/"benchmark_replay.csv"),
         uncertainty_sha256=digest(output/"uncertainty_transfer.csv")))
    save(output/"outputs/metrics/data_audit.json",read_json(output/"build_receipt.json"))
    atomic(output/"outputs/logs/data_audit.md",
           f"# Scoped final-system audit\n\nVerified {len(data['rows'])} pre-2024 rows and replayed {len(replay)} measured cases.\n")
    save(bundle/"bundle.json",manifest)
    print(f"Frozen bundle built from {len(data['rows'])} allowed archive rows",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    main(parser.parse_args().output)
