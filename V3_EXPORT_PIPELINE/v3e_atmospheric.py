"""Matched SO2 ablations with simultaneous paired temporal-block intervals."""

from datetime import timedelta
from time import perf_counter

import numpy as np
from scipy.optimize import lsq_linear

from . import v3a_baselines as b
from . import v3d_gfs_source as d
from . import v3d_weather as weather
from .contract import PRODUCTS, ROOT, digest, read_json, utc
from .v3a_dataset import atomic, csv_write, histories
from .v3a_multiyear_baselines import csv_rows
from .v3a_residual import CONFIG as RESIDUAL, EVAL, PROTOCOL, prechecks, verify_seals
from .v3c_predictability import controls, save
from .v3e_source import CONFIG, OUT, crop, preflight, read_cached

RAIN_PACKING_TOLERANCE = .05


def rain_features(start, middle, end):
    totals = np.stack((middle-start,end-middle))
    if np.min(totals)<-RAIN_PACKING_TOLERANCE:
        raise ValueError("Cumulative precipitation decreases beyond packing tolerance")
    return np.log1p(np.maximum(totals,0)),dict(min_rain_delta=float(totals.min()),packing_negative_cells=int((totals<0).sum()))


def features(start, middle, end, wind10):
    midpoint_rain, height, u850, v850, pressure = middle
    rain, checks = rain_features(start,midpoint_rain,end)
    ventilation = np.log1p(height*np.hypot(*wind10)/1000)
    winds = np.where(pressure>=85000,np.stack([u850,v850]),np.nan)
    return (np.concatenate([ventilation[None],winds,rain]),
            dict(**checks,underground_cells=int((pressure<85000).sum())))


def load_extra(row, original, grid):
    cycle = utc(row["cycle"])
    if row["cycle"]!=original["cycle"]:
        raise ValueError("V3D and V3E sources have different initializations")
    frames = {}
    for lead in (12,72,132):
        field = row["fields"][str(lead)]
        frames[lead] = crop(*read_cached(cycle,lead,field),grid)
    prior = next(f for f in original["files"] if f["lead"]==72)
    local = d.nc_path(cycle,72)
    if digest(local)!=prior["sha256"]:
        raise ValueError("V3D midpoint wind changed")
    wind = crop(*d.decode(local.read_bytes(),cycle,72,6,include_rain=True),grid)[:2]
    return features(frames[12][0],frames[72],frames[132][0],wind)


def load_rain(row, grid):
    cycle = utc(row["cycle"])
    frames = [crop(*read_cached(cycle,lead,row["rain_fields"][str(lead)]),grid)[0] for lead in (12,72,132)]
    rain, checks = rain_features(*frames)
    return np.concatenate([np.full((3,*rain.shape[1:]),np.nan),rain]),checks


def standardize(x, mean, scale):
    return np.nan_to_num((x-mean)/scale,nan=0.)


def fitted_parameters(x, residual, cols, penalty, constrained):
    selected = x[:,cols]
    mean = np.nanmean(selected,axis=0)
    scale = np.nanstd(selected,axis=0)
    if not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError("No training support for a declared feature")
    scale[scale==0] = 1.
    z = standardize(selected,mean,scale)
    gram = z.T@z/len(z)+penalty*np.eye(len(cols))
    rhs = z.T@residual/len(z)
    if constrained:
        root = np.linalg.cholesky(gram)
        upper = np.where(np.asarray(cols)>=3,0.,np.inf)
        fit = lsq_linear(root.T,np.linalg.solve(root,rhs),bounds=(-np.inf,upper))
        if not fit.success:
            raise ValueError("Constrained wet-removal fit failed")
        coeff = fit.x
    else:
        coeff = np.linalg.solve(gram,rhs)
    return mean,scale,coeff


def paired_bands(cases, picks, protocol, arm_divisor=1):
    """Use the frozen block sampler and simultaneous max-deviation bands."""
    block = 3
    if len(picks)//block<protocol["bootstrap_minimum_nominal_blocks"] or not np.all(np.diff(picks)==1):
        raise ValueError("The locked temporal-block design is unsupported")
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    starts = rng.integers(0,len(picks)-block+1,size=(protocol["bootstrap_draws"],(len(picks)+block-1)//block))
    draws = (starts[...,None]+np.arange(block)).reshape(starts.shape[0],-1)[:,:len(picks)]
    centers, replicates = [], []
    for candidate,reference in cases:
        if not (reference[draws].sum(axis=1)>0).all():
            raise ValueError("A paired bootstrap reference has zero loss")
        centers.append(1-candidate.sum()/reference.sum())
        replicates.append(1-candidate[draws].sum(axis=1)/reference[draws].sum(axis=1))
    estimates = np.asarray(centers)
    resamples = np.asarray(replicates)
    se = resamples.std(axis=1,ddof=1)
    standardized = np.divide(resamples-estimates[:,None],se[:,None],
                             out=np.zeros_like(resamples),where=se[:,None]>0)
    # Split the 5% familywise error budget across the two reused folds.
    critical = np.quantile(np.abs(standardized).max(axis=0),1-.025/arm_divisor,method="higher")
    raw = np.quantile(resamples,[.025,.975],axis=1)
    return [(float(lo),float(hi),float(est-critical*error),float(est+critical*error))
            for est,error,lo,hi in zip(estimates,se,*raw,strict=True)]


def cells(values, data, mask):
    lat,lon = data["lookup"][:,mask]
    return values[:,lat,lon].T.astype(np.float64)


def v3d_replay(data, maps, indices, targets, anchor, coeff):
    pred = anchor.copy()
    for k,i in enumerate(indices):
        if i in maps:
            mask = np.isfinite(targets[k])
            matrix = weather.weather_design(data,maps,i,mask)
            pred[k][mask] += (matrix@coeff).astype(np.float32)
    return pred


def mse_by_issue(truth, pred, mask):
    return np.where(mask,(truth.astype(np.float64)-pred)**2,0).sum(axis=(1,2))


def score(truth,pred,ref,mask,picks,meta,method,reference,stratum):
    metrics = b.finite_metrics(truth,pred,(ref,)*3,mask)
    return dict(**meta,status="MEASURED",method=method,reference=reference,stratum=stratum,
                mae=metrics["mae"],rmse=metrics["rmse"],r2=metrics["r2"],skill=metrics["skill_climatology"],
                n_origins=metrics["origins"],n_cells=metrics["valid_observations"],
                issue_sha256=weather.fingerprint(picks),mask_sha256=weather.fingerprint(mask))


def cohort_support(data, fold, maps, config):
    j = PRODUCTS.index(config["product"])
    cutoff = utc(fold["outer_fit_cutoff_utc"])
    end = utc(fold["outer_validation_end_exclusive_utc"])
    train = b.issues(data,j,5,fit_cutoff=cutoff)
    test = b.issues(data,j,5,after=cutoff,before=end)
    fit = sum(i in maps for i in train)
    validation = sum(i in maps for i in test)
    return dict(fit=fit,validation=validation,total=len(test),
                passes=fit>=config["minimum_training_origins"] and validation/len(test)>=config["minimum_validation_fraction"])


def evaluate_fold(data, hist, anchors, calendar, fold, base_maps, new_maps, saved_metrics, old_diagnostics, config, protocol, *,
                  active_arms,full_support):
    name = fold["id"]
    j = PRODUCTS.index(config["product"])
    cutoff = utc(fold["outer_fit_cutoff_utc"])
    climo = b.seasonal(data["gas"][:,j],calendar,b.train_labels(data,j,cutoff),read_json(EVAL/"B0.json"))
    train,test,y,truth,fit_anchor,validation,_,anchor = controls(data,hist,anchors,calendar,climo,fold,j,5)
    assert anchor=="B3"
    masks = np.isfinite(truth)
    saved = next(r for r in saved_metrics if r["fold"]==name and r["product"]=="SO2" and
                 r["scope"]=="original_delivery_evidenced" and r["season"]=="all" and
                 r["method"]=="lagged_era5_gfs" and r["reference"]=="B3")
    diag = next(r for r in old_diagnostics if r["fold"]==name and r["product"]=="SO2" and
                r["scope"]=="original_delivery_evidenced")
    coeff = np.asarray(diag["coefficients"]["lagged_era5_gfs"])
    validation["V3D"] = v3d_replay(data,base_maps,test,truth,validation[anchor],coeff)
    v3d_metrics = b.finite_metrics(truth,validation["V3D"],(validation[anchor],)*3,masks)
    if ((saved["issue_sha256"],saved["mask_sha256"],int(saved["n_cells"])) !=
            (weather.fingerprint(test),weather.fingerprint(masks),int(masks.sum())) or
            not np.isclose(float(saved["rmse"]),v3d_metrics["rmse"],rtol=2e-6,atol=1e-12)):
        raise ValueError("Frozen V3D forecasts or cohort failed replay")
    fit = [(k,i) for k,i in enumerate(train) if i in new_maps]
    avail = [(k,i) for k,i in enumerate(test) if i in new_maps]
    reduced = len(active_arms)<len(config["arms"])
    meta = dict(fold=name,product="SO2",horizon_days=5,scope="rain_contingency" if reduced else "full_atmospheric",
                fit_weather_origins=len(fit),
                test_weather_origins=len(avail),test_total_origins=len(test))
    detail = dict(**meta,full_atmospheric_support=full_support,v3d_replay_rmse=v3d_metrics["rmse"],frozen_rmse=float(saved["rmse"]))
    rows = [dict(**{**meta,"fit_weather_origins":full_support["fit"],"test_weather_origins":full_support["validation"],
                    "scope":"full_atmospheric"},status="NOT_RUN_COVERAGE",method=arm,reference="",stratum="all")
            for arm in config["arms"] if arm not in active_arms]
    if len(fit)<config["minimum_training_origins"] or len(avail)/len(test)<config["minimum_validation_fraction"]:
        return rows+[dict(**meta,status="NOT_RUN_COVERAGE",method=arm,reference="",stratum="all")
                     for arm in active_arms],detail
    fit_pred = v3d_replay(data,base_maps,train,y,fit_anchor,coeff)
    x = np.concatenate([cells(new_maps[i],data,np.isfinite(y[k])) for k,i in fit])
    residual = np.concatenate([(y[k]-fit_pred[k])[np.isfinite(y[k])].astype(np.float64) for k,_ in fit])
    models = {}
    meta["stress_withheld_origins"] = len(avail[4::5])
    for arm,cols in active_arms.items():
        mean,scale,weights = fitted_parameters(x,residual,cols,config["ridge_penalty_per_cell"],arm==config["constrained_arm"])
        models[arm] = dict(mean=mean.tolist(),scale=scale.tolist(),weights=weights.tolist())
        forecast = validation["V3D"].copy()
        for k,i in avail:
            selected = cells(new_maps[i],data,masks[k])[:,cols]
            forecast[k][masks[k]] += (standardize(selected,mean,scale)@weights).astype(np.float32)
        validation[arm] = forecast
    detail["weights"] = models
    used_cols = sorted({i for cols in active_arms.values() for i in cols})
    fit_means = np.nanmean(x[:,used_cols],axis=0)
    detail["feature_fit"] = {config["feature_order"][i]:float(v) for i,v in zip(used_cols,fit_means,strict=True)}
    test_values = np.concatenate([cells(new_maps[i],data,data["domain"]) for _,i in avail])
    validation_means = np.nanmean(test_values[:,used_cols],axis=0)
    detail["feature_validation"] = {config["feature_order"][i]:float(v) for i,v in zip(used_cols,validation_means,strict=True)}
    headline, comparisons = [], []
    fixed_sse = {ref:mse_by_issue(truth,validation[ref],masks) for ref in config["references"]}
    for method in active_arms:
        pred = validation[method]
        sse = mse_by_issue(truth,pred,masks)
        for ref in config["references"]:
            headline.append(score(truth,pred,validation[ref],masks,test,meta,method,ref,"all"))
            comparisons.append((sse,fixed_sse[ref]))
    intervals = paired_bands(comparisons,test,protocol,arm_divisor=len(config["arms"]) if reduced else 1)
    for row, interval in zip(headline,intervals,strict=True):
        row.update(dict(zip(("ci_lo","ci_hi","simultaneous_lo","simultaneous_hi"),interval,strict=True)))
    rows.extend(headline)
    months = np.array([(data["dates"][i]+timedelta(days=2.5)).month for i in test])
    for method in active_arms:
        pred = validation[method]
        baseline = validation["V3D"]
        sensitivity = pred.copy()
        dropped = [k for k,_ in avail[4::5]]
        sensitivity[dropped] = baseline[dropped]
        groups = [("missing_stress",np.arange(len(test)),sensitivity)]+[
            (season,np.flatnonzero(np.isin(months,season_months)),pred) for season, season_months in weather.SEASONS.items()]
        for label, selection, prediction in groups:
            args = truth[selection],prediction[selection],baseline[selection],masks[selection],test[selection]
            row = score(*args,meta,method,"V3D",label)
            ci = b.paired_interval(*args,5,protocol)
            row.update(ci_lo=ci.get("ci_damped_skill_lo"),ci_hi=ci.get("ci_damped_skill_hi"),
                       uncertainty=ci["uncertainty_status"])
            rows.append(row)
    return rows,detail


def main():
    start = perf_counter()
    config, old_config, original, seal = preflight()
    protected = {ROOT/p:h for p,h in seal["inputs"].items()}
    protocol = read_json(PROTOCOL)
    folds = [f for f in protocol["folds"] if f["id"] in config["folds"]]
    data, baseline_seals = prechecks(read_json(RESIDUAL),protocol)
    verify_seals(baseline_seals)
    acq = OUT/"acquisition.json"
    ledger = read_json(acq)
    if (ledger["config_sha256"]!=digest(CONFIG) or ledger["plan_sha256"]!=digest(OUT/"plan.json") or
            ledger["pilot_sha256"]!=digest(OUT/"pilot.json") or [r["issue"] for r in ledger["rows"]]!=seal["issues"]):
        raise ValueError("Regional data are outside the sealed acquisition plan")
    lookup = {date:i for i,date in enumerate(data["dates"])}
    grid = read_json(ROOT/"V3A_DATASET_VERSION.json")["weather_grid"]
    base_maps = {lookup[utc(r["issue"])]:weather.weather_at(utc(r["issue"]),r,old_config,grid) for r in original}
    if "rain_contingency_sha256" in ledger and ledger["rain_contingency_sha256"]!=digest(OUT/"rain_contingency_config.json"):
        raise ValueError("The rain contingency specification changed")
    new_maps, rain_maps, support = {}, {}, []
    for row,prior in zip(ledger["rows"],original,strict=True):
        i = lookup[utc(row["issue"])]
        if row.get("rain_status")=="COMPLETE":
            try:
                maps, checks = load_rain(row,grid)
                rain_maps[i] = maps
                support.append(dict(issue=row["issue"],scope="rain_contingency",status="MEASURED",**checks))
            except ValueError as exc:
                if str(exc)!="Cumulative precipitation decreases beyond packing tolerance":
                    raise
                support.append(dict(issue=row["issue"],scope="rain_contingency",status="REJECTED_NONMONOTONE_CUMULATIVE_RAIN"))
        if row["status"]!="COMPLETE":
            continue
        try:
            maps, checks = load_extra(row,prior,grid)
        except ValueError as exc:
            if str(exc)!="Cumulative precipitation decreases beyond packing tolerance":
                raise
            support.append(dict(issue=row["issue"],scope="full_atmospheric",status="REJECTED_NONMONOTONE_CUMULATIVE_RAIN"))
            continue
        new_maps[i] = maps
        support.append(dict(issue=row["issue"],scope="full_atmospheric",status="MEASURED",**checks))
    save(OUT/"physical_support.json",support)
    hist, anchors = histories(data)
    calendar = b.calendar(data["dates"])
    saved = csv_rows(d.OUT/"metrics.csv")
    previous_diagnostics = read_json(d.OUT/"diagnostics.json")
    rows, diagnostics = [], []
    full_support = {fold["id"]:cohort_support(data,fold,new_maps,config) for fold in folds}
    reduced = "rain_contingency_sha256" in ledger and not all(x["passes"] for x in full_support.values())
    active_maps = rain_maps if reduced else new_maps
    active = {"full_rain":config["arms"]["full_rain"]} if reduced else config["arms"]
    for fold in folds:
        result, detail = evaluate_fold(data,hist,anchors,calendar,fold,base_maps,active_maps,saved,previous_diagnostics,config,
                                       protocol,active_arms=active,full_support=full_support[fold["id"]])
        rows.extend(result)
        diagnostics.append(detail)
        print(fold["id"],sum(r["status"]=="MEASURED" for r in result),detail["fit_weather_origins"],detail["test_weather_origins"],flush=True)
    path = OUT/"metrics.csv"
    csv_write(path,rows,list(dict.fromkeys(k for r in rows for k in r)))
    save(OUT/"diagnostics.json",diagnostics)
    verify_seals(protected)
    receipt = dict(seconds=perf_counter()-start,archive_rows=len(data["rows"]),predecessor_seals=len(protected),
                   atmosphere_issues=len(new_maps),rain_supported_issues=len(rain_maps),rain_contingency_used=reduced,
                   measured_rows=sum(r["status"]=="MEASURED" for r in rows),
                   config_sha256=digest(CONFIG),acquisition_sha256=digest(acq),metrics_sha256=digest(path),
                   development_2024_access=False,final_access=False,neural_training=False)
    save(OUT/"run_receipt.json",receipt)
    save(OUT/"outputs/metrics/data_audit.json",receipt)
    atomic(OUT/"outputs/logs/data_audit.md",
           f"# V3E data audit\n\nVerified {len(data['rows'])} pre-2024 product rows and all V3D baseline grids, targets and issue masks.\n")


if __name__=="__main__":
    main()
