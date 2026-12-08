"""Statistical baselines on the sealed, complete 2023 pilot, with explicit as-of joins."""

import argparse
from datetime import timedelta
import json
from pathlib import Path
import time

import numpy as np

from .contract import PRODUCTS, ROOT, digest, read_json, utc
from .v3a_dataset import HORIZONS, atomic, csv_write, histories, read_archive

CONFIGS = ROOT/"V3A_BASELINE_CONFIGS"
INPUT_NAMES = (
    "latest_NO2", "latest_CO", "latest_SO2", "age_NO2", "age_CO", "age_SO2",
    "has_NO2", "has_CO", "has_SO2", "annual_sin", "annual_cos", "semiannual_sin", "semiannual_cos",
    "grid_row", "grid_col", "damped_persistence",
)
PATTERN_FIELDS = ("spatial_pattern_r2", "temporal_anomaly_r2")
METRIC_FIELDS = (
    "product","horizon_days","method","status","mae","rmse","r2","skill_climatology",
    "skill_persistence","skill_damped_persistence","valid_observations","origins",
    "fit_origins","inner_validation_origins","ridge_alpha","tau_days","ci_damped_skill_lo",
    "ci_damped_skill_hi","uncertainty_status","detail",
)


def calendar(dates):
    phase=np.array([(d.timetuple().tm_yday-1)/365.25*2*np.pi for d in dates])
    return np.column_stack([np.ones(len(dates)),np.sin(phase),np.cos(phase),np.sin(2*phase),np.cos(2*phase)])


def seasonal(series, basis, sample, cfg):
    t=basis[sample]
    values=series[sample].reshape(len(sample),-1).astype(np.float64)
    good=np.isfinite(values)
    if not good.any():
        raise ValueError("No available training labels to fit seasonal climatology")
    y=np.where(good,values,0.)
    penalty=np.diag([1e-6]+[cfg["penalty"]]*(t.shape[1]-1))
    equations=np.einsum('ti,tj,tx->xij',t,t,good,optimize=True)+penalty
    right=np.einsum('ti,tx->xi',t,y,optimize=True)
    fit=np.linalg.solve(equations,right[...,None])[...,0]
    state_count=good.sum(axis=1)
    state_system=t.T@(t*state_count[:,None])+penalty*series.shape[1]*series.shape[2]
    statewide=np.linalg.solve(state_system,t.T@y.sum(axis=1))
    fit[good.sum(axis=0)<cfg["minimum_cell_training_observations"]]=statewide
    return (basis@fit.T).reshape(series.shape).astype(np.float32)


def train_labels(data,j,cutoff):
    return [i for i,d in enumerate(data["dates"]) if d+timedelta(days=5)<=cutoff and
            (i,j) in data["ready"] and data["ready"][i,j]<=cutoff]


def issues(data,j,lead,*,fit_cutoff=None,after=None,before=None):
    stride=lead//5-1
    selected=[]
    for i,d in enumerate(data["dates"][:len(data["dates"])-stride]):
        k=i+stride
        if i not in data["weather"] or (k,j) not in data["ready"] or not np.isfinite(data["gas"][k,j]).any():
            continue
        if fit_cutoff is not None and (d+timedelta(days=lead)>fit_cutoff or data["ready"][k,j]>fit_cutoff):
            continue
        if after is not None and d<after:
            continue
        if before is not None and d+timedelta(days=lead)>before:
            continue
        selected.append(i)
    return np.asarray(selected,dtype=np.int64)


def anchor_predictions(clim, gases, anchors, pick, lead, tau):
    target=pick+lead//5-1
    past=anchors[pick]
    obs=gases[pick]
    y,x=np.indices(clim.shape[1:])
    history_clim=clim[np.maximum(past,0),y,x]
    anomaly=np.where(past>=0,obs-history_clim,0.)
    spacing=(target[:,None,None]-past)*5
    base=clim[target]
    return base,np.where(past>=0,obs,base),base+anomaly*np.exp(-spacing/tau)


def fit_tau(y,clim,gas,anchors,picks,lead,options):
    target=y[picks+lead//5-1]
    return min(options,key=lambda tau:float(np.nanmean((anchor_predictions(clim,gas,anchors,picks,lead,tau)[2]-target)**2)))


def design(data,history,anchors,cal,picks,lead,j,base,*,weather=True):
    target=picks+lead//5-1
    y=data["gas"][target,j]
    row,col=np.indices(y.shape[1:])
    latrow,lngcol=data["lookup"]
    features=[]
    for k,i in enumerate(picks):
        mask=np.isfinite(y[k])
        previous=history[i,:,mask]
        age=anchors[i,:,mask]
        weather_values=data["weather"][i][:,latrow[mask],lngcol[mask]].T
        if weather=="state_mean":
            domain=data["domain"]
            average=data["weather"][i][:,latrow[domain],lngcol[domain]].mean(axis=1)
            weather_values=np.broadcast_to(average,(mask.sum(),len(average)))
        z=np.column_stack([previous,np.where(age>=0,(i-age)*5,np.nan),age>=0,
                           np.broadcast_to(cal[target[k],1:],(mask.sum(),cal.shape[1]-1)),
                           row[mask],col[mask],base[k][mask]])
        if weather:
            z=np.column_stack([z,weather_values])
        features.append(z.astype(np.float32))
    valid=np.isfinite(y)
    return np.concatenate(features), (y-base)[valid], y, valid


def learner(model,cfg,alpha):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    imputer=SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=False)
    if model=="B3":
        return make_pipeline(imputer,StandardScaler(),Ridge(alpha=alpha,solver=cfg["solver"]))
    from lightgbm import LGBMRegressor
    return make_pipeline(imputer,LGBMRegressor(**cfg["parameters"]))


def supervised_predict(method, train, test, cfg, alpha, base, *, return_model=False):
    model=learner(method,cfg,alpha)
    train_x, train_y = train[:2]
    test_x = test[0]
    if method == "B3":
        # The Ridge system can be ill-conditioned in float32 when predictors repeat.
        precision = cfg["fit_precision"]
        train_x = train_x.astype(precision)
        train_y = train_y.astype(precision)
        test_x = test_x.astype(precision)
    model.fit(train_x,train_y)
    prediction=np.full(test[2].shape,np.nan,np.float32)
    prediction[test[3]]=base[test[3]]+model.predict(test_x)
    return (prediction, model) if return_model else prediction


def finite_metrics(y,pred,comparators,mask):
    if not mask.any():
        return dict(valid_observations=0,origins=0)
    obs=y[mask].astype(np.float64)
    error=pred[mask].astype(np.float64)-obs
    mse=float(np.mean(error**2))
    scale=float(np.mean((obs-obs.mean())**2))
    refs=[float(np.mean((v[mask].astype(np.float64)-obs)**2)) for v in comparators]
    return dict(mae=float(np.mean(np.abs(error))),rmse=float(np.sqrt(mse)),r2=1-mse/scale if scale else None,
                **dict(zip(("skill_climatology","skill_persistence","skill_damped_persistence"),
                           [1-mse/v if v else None for v in refs],strict=True)),
                valid_observations=int(mask.sum()),origins=int(mask.any(axis=(1,2)).sum()))


def pattern_metrics(y, prediction, mask):
    def centered_score(axis):
        count=mask.sum(axis=axis,keepdims=True)
        observed=np.where(mask,y,0).astype(np.float64)
        estimated=np.where(mask,prediction,0).astype(np.float64)
        observed_mean=observed.sum(axis=axis,keepdims=True)/np.maximum(count,1)
        estimated_mean=estimated.sum(axis=axis,keepdims=True)/np.maximum(count,1)
        observed=np.where(mask,observed-observed_mean,0)
        estimated=np.where(mask,estimated-estimated_mean,0)
        total=np.square(observed).sum()
        return float(1-np.square(estimated-observed).sum()/total) if total>0 else None
    return dict(spatial_pattern_r2=centered_score((1,2)),temporal_anomaly_r2=centered_score(0))


def paired_interval(y,pred,ref,mask,picks,lead,protocol):
    block=max(3,lead//5)
    if len(picks)//block<protocol["bootstrap_minimum_nominal_blocks"] or not np.all(np.diff(picks)==1):
        return dict(uncertainty_status="INCONCLUSIVE_INSUFFICIENT_ORIGIN_BLOCKS")
    e=np.where(mask,(pred.astype(np.float64)-y)**2,0.).sum(axis=(1,2))
    b=np.where(mask,(ref.astype(np.float64)-y)**2,0.).sum(axis=(1,2))
    rng=np.random.default_rng(protocol["bootstrap_seed"])
    starts=rng.integers(0,len(picks)-block+1,size=(protocol["bootstrap_draws"],(len(picks)+block-1)//block))
    samples=(starts[...,None]+np.arange(block)).reshape(starts.shape[0],-1)[:,:len(picks)]
    den=b[samples].sum(axis=1)
    if not (den>0).all():
        return dict(uncertainty_status="INCONCLUSIVE_ZERO_REFERENCE_ERROR")
    lo,hi=np.quantile(1-e[samples].sum(axis=1)/den,[.025,.975])
    return dict(uncertainty_status="MEASURED_PILOT_MOVING_ORIGIN_BLOCKS",ci_damped_skill_lo=float(lo),ci_damped_skill_hi=float(hi))


def slices(data,picks,lead,y,anchors,elevated):
    dates=[data["dates"][k]+timedelta(days=lead-2.5) for k in picks]
    mask=np.isfinite(y)
    seasons={"DJF":(12,1,2),"MAM":(3,4,5),"JJA":(6,7,8),"SON":(9,10,11)}
    groups={f"season_{k}":mask&np.asarray([d.month in months for d in dates])[:,None,None] for k,months in seasons.items()}
    r,c=np.indices(data["domain"].shape)
    rmid,cmid=np.median(r[data["domain"]]),np.median(c[data["domain"]])
    for label,region in {"NW":(r<=rmid)&(c<=cmid),"NE":(r<=rmid)&(c>cmid),
                         "SW":(r>rmid)&(c<=cmid),"SE":(r>rmid)&(c>cmid)}.items():
        groups[f"region_{label}"]=mask&region
    groups.update(elevated_training_q90=mask&(y>=elevated), history_missing=mask&(anchors[picks]<0),
                  history_present=mask&(anchors[picks]>=0))
    return groups


def evaluate(run, output, *, data=None, protocol=None, config_dir=CONFIGS, co_analysis=None):
    start=time.perf_counter()
    if data is None:
        data=read_archive(run)
    if any(x["status"]!="MEASURED" for x in data["rows"]):
        raise ValueError("Baseline fitting requires all planned rows to verify")
    config_sha = {f.name:digest(f) for f in config_dir.glob("*.json")}
    multiyear=data["plan"].get("schema")=="airq-v3a-multiyear-1"
    if protocol is None:
        protocol=read_json(config_dir/"protocol.json")
    if (protocol["uses_sentinel2"] or protocol["development_2024_access"]!=multiyear or protocol["neural_training"] or
            tuple(protocol["horizons_days"])!=HORIZONS or read_json(ROOT/protocol["feature_schema"])["grid"]!=data["plan"]["grid"]):
        raise ValueError("Unexpected fitting scope or feature grid")
    config={f"B{k}":read_json(config_dir/f"B{k}.json") for k in range(5)}
    fit=utc(protocol["outer_fit_cutoff_utc"])
    inner=utc(protocol["inner_fit_cutoff_utc"])
    valid_end=utc(protocol["outer_validation_end_exclusive_utc"]) if multiyear else None
    if not data["dates"][0]<inner<fit<data["dates"][-1]:
        raise ValueError("Invalid preview split")
    basis=calendar(data["dates"])
    hist,anchors=histories(data)
    rows=[]; ablation=[]; details=[]; weather_skill=[]; regional_skill=[]
    for j,product in enumerate(PRODUCTS):
        y=data["gas"][:,j]; gas=hist[:,j]; anchor=anchors[:,j]
        train_index=train_labels(data,j,fit)
        inner_index=train_labels(data,j,inner)
        clim=seasonal(y,basis,train_index,config["B0"])
        cvclim=seasonal(y,basis,inner_index,config["B0"])
        threshold=float(np.nanquantile(y[train_index],.90))
        if co_analysis is not None and product=="CO":
            co_analysis.autocorrelation(y,clim,train_index)
        for lead in HORIZONS:
            train=issues(data,j,lead,fit_cutoff=fit)
            test=issues(data,j,lead,after=fit,before=valid_end)
            cvfit=issues(data,j,lead,fit_cutoff=inner)
            cvtest=issues(data,j,lead,after=inner,before=fit,fit_cutoff=fit)
            base=dict(product=product,horizon_days=lead,fit_origins=len(train),inner_validation_origins=len(cvtest))
            if len(train)<protocol["minimum_fit_origins"] or not len(test):
                rows.extend(dict(**base,method=m,status="NOT RUN",detail="Insufficient causal fitting or evaluation origins") for m in config)
                continue
            tau=fit_tau(y,clim,gas,anchor,train,lead,config["B2"]["tau_days"])
            predictions=list(anchor_predictions(clim,gas,anchor,test,lead,tau))
            test_y=y[test+lead//5-1]; valid=np.isfinite(test_y)
            base_train=anchor_predictions(clim,gas,anchor,train,lead,tau)[2]
            base_test=predictions[2]
            can_tune=len(cvfit)>=protocol["minimum_fit_origins"] and len(cvtest)>=protocol["minimum_inner_validation_origins"]
            alpha={}
            weather_predictions={}
            if can_tune:
                cvtau=fit_tau(y,cvclim,gas,anchor,cvfit,lead,config["B2"]["tau_days"])
                ca=anchor_predictions(cvclim,gas,anchor,cvfit,lead,cvtau)[2]
                cb=anchor_predictions(cvclim,gas,anchor,cvtest,lead,cvtau)[2]
                for weather in (True,False,"state_mean"):
                    X=design(data,hist,anchors,basis,cvfit,lead,j,ca,weather=weather)
                    Y=design(data,hist,anchors,basis,cvtest,lead,j,cb,weather=weather)
                    alpha[weather]=min(config["B3"]["alphas"],key=lambda a:float(np.nanmean((supervised_predict("B3",X,Y,config["B3"],a,cb)-Y[2])**2)))
            for weather in (True,False,"state_mean"):
                X=design(data,hist,anchors,basis,train,lead,j,base_train,weather=weather)
                Y=design(data,hist,anchors,basis,test,lead,j,base_test,weather=weather)
                for m in ("B3","B4"):
                    result=rows if weather is True else ablation
                    name=m if weather is True else f"{m}_state_mean_ERA5" if weather else f"{m}_without_ERA5"
                    if m=="B3" and not can_tune:
                        result.append(dict(**base,method=name,status="NOT RUN",detail="No sufficient issue-ordered inner ridge tuning origins"))
                        continue
                    diagnostics=(co_analysis is not None and product=="CO" and m=="B4" and
                                 weather is True and lead in co_analysis.leads)
                    if diagnostics:
                        pred, model=supervised_predict(m,X,Y,config[m],None,base_test,return_model=True)
                        co_analysis.inspect(lead,X,Y,train,test,base_train,base_test,pred,model,config[m])
                    else:
                        pred=supervised_predict(m,X,Y,config[m],alpha.get(weather),base_test)
                    np.testing.assert_array_equal(np.isfinite(pred),valid)
                    weather_predictions[m,weather]=pred
                    result.append(dict(**base,method=name,status="MEASURED",tau_days=tau,ridge_alpha=alpha.get(weather) if m=="B3" else None,
                                       **finite_metrics(test_y,pred,predictions[:3],valid),
                                       **(pattern_metrics(test_y,pred,valid) if multiyear else {}),
                                       **paired_interval(test_y,pred,base_test,valid,test,lead,protocol)))
                    if weather is True:
                        append_slices(details,base,name,data,test,lead,test_y,pred,predictions[:3],anchor,threshold)
            for m in ("B3","B4"):
                if (m,True) not in weather_predictions:
                    continue
                with_weather,without_weather=(weather_predictions[m,b] for b in (True,False))
                stats=finite_metrics(test_y,with_weather,[without_weather]*3,valid)
                bounds=paired_interval(test_y,with_weather,without_weather,valid,test,lead,protocol)
                weather_skill.append(dict(product=product,horizon_days=lead,method=m,status="MEASURED",
                    skill_era5_vs_no_era5=stats["skill_climatology"],origins=stats["origins"],valid_observations=stats["valid_observations"],
                    ci_lo=bounds.get("ci_damped_skill_lo"),ci_hi=bounds.get("ci_damped_skill_hi"),
                    uncertainty_status=bounds["uncertainty_status"]))
                mean_weather=weather_predictions[m,"state_mean"]
                stats=finite_metrics(test_y,with_weather,[mean_weather]*3,valid)
                bounds=paired_interval(test_y,with_weather,mean_weather,valid,test,lead,protocol)
                regional_skill.append(dict(product=product,horizon_days=lead,method=m,status="MEASURED",
                    skill_native_vs_state_mean_era5=stats["skill_climatology"],origins=stats["origins"],valid_observations=stats["valid_observations"],
                    ci_lo=bounds.get("ci_damped_skill_lo"),ci_hi=bounds.get("ci_damped_skill_hi"),
                    uncertainty_status=bounds["uncertainty_status"]))
            for m,pred in zip(("B0","B1","B2"),predictions,strict=True):
                rows.append(dict(**base,method=m,status="MEASURED",tau_days=tau if m=="B2" else None,
                                 **finite_metrics(test_y,pred,predictions,valid),
                                 **(pattern_metrics(test_y,pred,valid) if multiyear else {}),
                                 **paired_interval(test_y,pred,base_test,valid,test,lead,protocol)))
                append_slices(details,base,m,data,test,lead,test_y,pred,predictions,anchor,threshold)
            print(product,lead,len(train),len(test),"inner",len(cvfit),len(cvtest),flush=True)
    output.mkdir(parents=True,exist_ok=True)
    fields=(*METRIC_FIELDS,*PATTERN_FIELDS) if multiyear else METRIC_FIELDS
    csv_write(output/"baseline_results.csv",sorted(rows,key=lambda x:(x["product"],x["horizon_days"],x["method"])),fields)
    csv_write(output/"weather_ablation.csv",ablation,fields)
    csv_write(output/"weather_skill_delta.csv",weather_skill,("product","horizon_days","method","status",
        "skill_era5_vs_no_era5","origins","valid_observations","ci_lo","ci_hi","uncertainty_status"))
    csv_write(output/"regional_weather_skill_delta.csv",regional_skill,("product","horizon_days","method","status",
        "skill_native_vs_state_mean_era5","origins","valid_observations","ci_lo","ci_hi","uncertainty_status"))
    csv_write(output/"stratified_metrics.csv",details,(*METRIC_FIELDS,"slice"))
    atomic(output/"baseline_run.json",json.dumps(dict(status="MEASURED",runtime_seconds=time.perf_counter()-start,
           config_sha256=config_sha,plan_sha256=digest(run/"plan.json"),
           fitting_cutoff=protocol["outer_fit_cutoff_utc"],field_units="mol m-2",development_2024_access=multiyear),indent=2))


def append_slices(output,base,method,data,test,lead,y,pred,refs,anchor,threshold):
    for name,mask in slices(data,test,lead,y,anchor,threshold).items():
        output.append(dict(**base,method=method,slice=name,status="MEASURED" if mask.any() else "NOT RUN",
                           **finite_metrics(y,pred,refs,mask)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    evaluate(args.run,args.out)
