"""Matched chronological forecast-weather ablation on sealed V3A targets."""

import argparse
from datetime import timedelta
import hashlib
from time import perf_counter

import numpy as np

from . import v3a_baselines as b
from .contract import PRODUCTS, ROOT, digest, read_json, utc
from .v3a_dataset import atomic, csv_write, histories
from .v3a_multiyear_baselines import csv_rows
from .v3a_residual import CONFIG as RESIDUAL_CONFIG, EVAL, PROTOCOL, prechecks, probe, verify_seals
from .v3c_predictability import OUT as V3C, controls, save
from .v3d_gfs_source import CONFIG, OUT, cycle_at, decode, logged_delivery, nc_path

FEATURE_NAMES = ("wind_u_10m", "wind_v_10m", "wind_speed_10m", "log1p_sampled_rain")
SEASONS = {"winter": (1,2), "pre_monsoon": (3,4,5), "southwest_monsoon": (6,7,8,9), "northeast_monsoon": (10,11,12)}


def plan():
    config, protocol = read_json(CONFIG), read_json(PROTOCOL)
    if (config["folds"] != ["fold_2022","fold_2023"] or config["horizon_days"] != 5 or
            any(config[k] for k in ("development_2024_access","final_access","neural_training"))):
        raise ValueError("Unpermitted experiment scope")
    protected = {ROOT/p:h for p,h in read_json(V3C/"input_seal.json")["inputs"].items()}
    entry = read_json(ROOT/"V3A_EXPERIMENT_REGISTRY.json")["v3c_predictability"]
    protected[ROOT/"V3C_EXPERIMENT_CONFIG.json"] = entry["config_sha256"]
    protected[ROOT/"V3C_EXPERIMENT_RESULTS.csv"] = entry["results_sha256"]
    for path in (ROOT/"V3C_PREDICTABILITY_ANALYSIS.md", ROOT/"V3C_RESEARCH_DECISION.md"):
        protected[path] = digest(path)
    verify_seals(protected)
    data, baseline_seals = prechecks(read_json(RESIDUAL_CONFIG),protocol)
    protected.update(baseline_seals)
    folds = [x for x in protocol["folds"] if x["id"] in config["folds"]]
    candidates = set()
    for fold in folds:
        fit, end = map(utc,(fold["outer_fit_cutoff_utc"],fold["outer_validation_end_exclusive_utc"]))
        for j in range(len(PRODUCTS)):
            candidates.update(b.issues(data,j,5,fit_cutoff=fit))
            candidates.update(b.issues(data,j,5,after=fit,before=end))
    issues = []
    for date in (data["dates"][i] for i in sorted(candidates)):
        if date <= utc(config["first_cycle"]):
            continue
        cycle_at(date,config)
        issues.append(date.isoformat())
    weather_count = len(data["rows"])
    schedule = dict(config_sha256=digest(CONFIG),issues=issues, archive_rows=weather_count,
                    seals={str(path.relative_to(ROOT)):checksum for path,checksum in protected.items()})
    path = OUT/"schedule.json"
    if path.is_file() and read_json(path)!=schedule:
        raise ValueError("Existing weather run has a different schedule or seals")
    save(path,schedule)
    atomic(OUT/CONFIG.name,CONFIG.read_text(encoding="utf-8"))
    return config, protocol, folds, data, schedule


def aggregate(frames):
    u, v, rain = np.moveaxis(frames,1,0)
    return np.stack([u.mean(axis=0),v.mean(axis=0),np.hypot(u,v).mean(axis=0),np.log1p(rain.sum(axis=0))])


def weather_at(issue, row, config, grid):
    cycle = cycle_at(issue,config)
    if utc(row["issue"])!=issue or utc(row["cycle"])!=cycle or [r["lead"] for r in row["files"]]!=config["lead_hours"]:
        raise ValueError("Saved forecast chronology differs from the plan")
    dx,_,west,_,dy,north = grid["transform"]
    if grid["crs"]!="EPSG:4326" or not np.allclose([dx,dy],[.25,-.25]):
        raise ValueError("Unexpected ERA5 crop coordinates")
    x = west+(np.arange(grid["width"])+.5)*dx
    y = north+(np.arange(grid["height"])+.5)*dy
    frames = []
    for record in row["files"]:
        local = nc_path(cycle,record["lead"])
        if digest(local)!=record["sha256"]:
            raise ValueError("Saved regional field does not match its seal")
        lat,lon,frame = decode(local.read_bytes(),cycle,record["lead"],config["precipitation_window_hours"])
        row_idx = np.argmin(abs(y[:,None]-lat),axis=1)
        col_idx = np.argmin(abs(x[:,None]-lon),axis=1)
        if not np.allclose(lat[row_idx],y) or not np.allclose(lon[col_idx],x):
            raise ValueError("ERA5/GFS centers do not align")
        frames.append(frame[:,row_idx][:,:,col_idx])
    return aggregate(np.stack(frames))


def columns(era5_width):
    era5 = list(range(1,1+era5_width))
    gfs = list(range(1+era5_width,1+era5_width+len(FEATURE_NAMES)))
    return dict(bias=[0], lagged_era5=[0,*era5], gfs_transport=[0,*gfs[:-1]],
                gfs_transport_rain=[0,*gfs],lagged_era5_gfs=[0,*era5,*gfs])


def fingerprint(values):
    return hashlib.sha256(np.asarray(values).tobytes()).hexdigest()


def weather_design(data, fields, issue, mask):
    lat, lon = data["lookup"][:,mask]
    era5 = data["weather"][issue][:,lat,lon].T
    gfs = fields[issue][:,lat,lon].T
    design = np.column_stack([np.ones(mask.sum()),era5,gfs]).astype(np.float64)
    if not np.isfinite(design).all():
        raise ValueError("Missing input on the locked target support")
    return design


def score_case(data, fields, hist, anchors, calendar, fold, j, climo, config, protocol, cohort, scope):
    lead = config["horizon_days"]
    product = PRODUCTS[j]
    train,test,y,truth,train_anchor,validation,references,anchor = controls(
        data,hist,anchors,calendar,climo,fold,j,lead)
    fit_ok = np.isin(train,list(fields))
    valid_ok = np.isin(test,list(fields))
    n_fit = int(fit_ok.sum())
    n_val = int(valid_ok.sum())
    valid = np.isfinite(truth)
    mask_sha, issue_sha = fingerprint(valid),fingerprint(test)
    if cohort[fold["id"],product] != (mask_sha,issue_sha):
        raise ValueError("Fold origins or masks differ from V3C")
    meta = dict(fold=fold["id"],product=product,horizon_days=lead,anchor=anchor,scope=scope,
                fit_weather_origins=n_fit,validation_weather_origins=n_val,validation_origins=len(test))
    if n_fit<config["minimum_training_origins"] or n_val/len(test)<config["minimum_complete_fraction_per_fold"]:
        return [dict(**meta,status="NOT_RUN_COVERAGE",season="all",method=arm,reference="",mask_sha256=mask_sha,
                     issue_sha256=issue_sha) for arm in config["arms"]],None
    start=perf_counter()
    era5_width = data["weather"][train[0]].shape[0]
    arms = columns(era5_width)
    if list(arms)!=config["arms"]:
        raise ValueError("Unexpected prespecified ablations")
    size = 1+era5_width+len(FEATURE_NAMES)
    gram = np.zeros((size,size))
    rhs = np.zeros(size)
    for idx in np.flatnonzero(fit_ok):
        mask = np.isfinite(y[idx])
        x = weather_design(data,fields,train[idx],mask)
        gram += x.T@x
        rhs += x.T@(y[idx]-train_anchor[idx])[mask]
    weights = {arm:probe(gram[np.ix_(cols,cols)],rhs[cols],config["ridge_penalty_per_cell"]) for arm,cols in arms.items()}
    for name in arms:
        validation[name] = validation[anchor].copy()
    for k in np.flatnonzero(valid_ok):
        mask = valid[k]
        x = weather_design(data,fields,test[k],mask)
        for name,cols in arms.items():
            validation[name][k][mask] += (x[:,cols]@weights[name]).astype(np.float32)
    midpoints = [data["dates"][i]+timedelta(days=2.5) for i in test]
    phase_slices = {"all":np.arange(len(test)), **{season:np.flatnonzero([d.month in months for d in midpoints])
                                         for season,months in SEASONS.items()}}
    nested = dict(bias=[],lagged_era5=["bias"],gfs_transport=["bias","lagged_era5"],
                  gfs_transport_rain=["gfs_transport","lagged_era5"],lagged_era5_gfs=["lagged_era5","gfs_transport_rain","bias"])
    rows = []
    for season,sels in phase_slices.items():
        selected = test[sels]
        masks = valid[sels]
        target = truth[sels]
        for method in arms:
            pred = validation[method][sels]
            patterns = b.pattern_metrics(target,pred,masks)
            correction = (pred-validation[anchor][sels])[masks].astype(np.float64)
            residual = (target-validation[anchor][sels])[masks].astype(np.float64)
            coherence = float(np.corrcoef(correction,residual)[0,1]) if np.std(correction)>0 and np.std(residual)>0 else None
            for ref in dict.fromkeys([*references,*nested[method]]):
                base = validation[ref][sels]
                stats = b.finite_metrics(target,pred,(base,)*3,masks)
                ci = b.paired_interval(target,pred,base,masks,selected,lead,protocol)
                rows.append(dict(**meta,status="MEASURED",season=season,method=method,reference=ref,
                                 n_origins=stats["origins"],n_cells=stats["valid_observations"],mae=stats["mae"],
                                 rmse=stats["rmse"],r2=stats["r2"],skill=stats["skill_climatology"],
                                 ci_lo=ci.get("ci_damped_skill_lo"),ci_hi=ci.get("ci_damped_skill_hi"),
                                 correction_residual_pearson=coherence,**patterns,
                                 uncertainty=ci["uncertainty_status"],mask_sha256=fingerprint(masks),
                                 issue_sha256=fingerprint(selected)))
    loc_lat,loc_lon = data["lookup"][:,data["domain"]]
    stats = {}
    for phase, idxs in (("fit",train[fit_ok]),("validation",test[valid_ok])):
        values = np.concatenate([fields[i][:,loc_lat,loc_lon] for i in idxs],axis=1)
        stats[phase] = {key:dict(mean=float(x.mean()),sd=float(x.std()),p90=float(np.quantile(x,.9)))
                        for key,x in zip(FEATURE_NAMES,values,strict=True)}
    for phase,values,climo_indices in (("fit",y[fit_ok],train[fit_ok]),("validation",truth,test)):
        anomaly = values-climo[climo_indices]
        stats[phase]["target_anomaly"] = dict(mean=float(np.nanmean(anomaly)),sd=float(np.nanstd(anomaly)))
    return rows,dict(**meta,seconds=perf_counter()-start,feature_stats=stats,
                     coefficients={key:w.tolist() for key,w in weights.items()})


def evaluate(config, protocol, folds, data, schedule):
    acquisition_path = OUT/"acquisition.json"
    acq = read_json(acquisition_path)
    if (acq["config_sha256"]!=digest(CONFIG) or acq["schedule_sha256"]!=digest(OUT/"schedule.json") or
            acq["pilot_sha256"]!=digest(OUT/"pilot.json")):
        raise ValueError("Forecast acquisition seals are incompatible")
    if [r["issue"] for r in acq["rows"]]!=schedule["issues"]:
        raise ValueError("Forecast acquisition differs from the fixed schedule")
    group = {utc(r["issue"]):r for r in acq["rows"] if r["status"]=="MEASURED"}
    if not group:
        raise ValueError("No valid weather acquired")
    grid = read_json(ROOT/"V3A_DATASET_VERSION.json")["weather_grid"]
    date_index = {d:i for i,d in enumerate(data["dates"])}
    fields = {date_index[d]:weather_at(d,r,config,grid) for d,r in group.items()}
    evidence = {date_index[d]:fields[date_index[d]] for d,r in group.items() if logged_delivery(r,config)}
    scopes = {"original_delivery_evidenced":evidence}
    if len(evidence)!=len(fields):
        scopes["retrospective_mixed_delivery"] = fields
    hist, anchors = histories(data)
    calendar = b.calendar(data["dates"])
    scored = V3C/"predictions_scored.csv"
    if digest(scored)!=read_json(V3C/"run_receipt.json")["results_sha256"]:
        raise ValueError("V3C matched cohort receipt differs")
    cohort = {(r["fold"],r["product"]):(r["mask_sha256"],r["issue_sha256"]) for r in
              csv_rows(scored) if r["horizon_days"]=="5"}
    rows, diagnostics = [], []
    for fold in folds:
        cutoff = utc(fold["outer_fit_cutoff_utc"])
        for j, product in enumerate(PRODUCTS):
            climo = b.seasonal(data["gas"][:,j],calendar,b.train_labels(data,j,cutoff),read_json(EVAL/"B0.json"))
            for scope, maps in scopes.items():
                result, detail = score_case(data,maps,hist,anchors,calendar,fold,j,climo,config,protocol,cohort,scope)
                rows.extend(result)
                if detail:
                    diagnostics.append(detail)
                print(f"{fold['id']} {product} {scope} {result[0]['status']}",flush=True)
    verified = {ROOT/p:h for p,h in schedule["seals"].items()}
    verify_seals(verified)
    headers=list(dict.fromkeys(k for row in rows for k in row))
    csv_write(OUT/"metrics.csv",rows,headers)
    save(OUT/"diagnostics.json",diagnostics)
    audit=dict(archive_rows=schedule["archive_rows"],predecessor_seals=len(verified),measured_rows=sum(r["status"]=="MEASURED" for r in rows),
               archive_scope_end_exclusive="2024-01-01T00:00:00Z",development_2024_access=False,final_access=False,neural_training=False,
               results_sha256=digest(OUT/"metrics.csv"),acquisition_sha256=digest(acquisition_path))
    save(OUT/"outputs/metrics/data_audit.json",audit)
    atomic(OUT/"outputs/logs/data_audit.md",f"# V3D scoped data audit\n\nVerified {audit['archive_rows']} pre-2024 data rows and {audit['predecessor_seals']} predecessor artifact seals. Validation origins and masks match V3C by checksum.\n")
    return audit


def main(stage):
    start = perf_counter()
    config, protocol, folds, data, schedule = plan()
    print(f"{len(schedule['issues'])} candidate issue cycles and {schedule['archive_rows']} sealed pre-2024 archive rows in {perf_counter()-start:.1f}s",flush=True)
    if stage=="evaluate":
        result = evaluate(config,protocol,folds,data,schedule)
        save(OUT/"run_receipt.json",dict(**result,seconds=perf_counter()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("plan","evaluate"))
    main(parser.parse_args().stage)
