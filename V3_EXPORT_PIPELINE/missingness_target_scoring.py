"""One-pass supplementary scoring and independent arithmetic checks."""

from datetime import timedelta
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from . import missingness_metrics as metrics
from . import missingness_supplement as s
from .contract import PRODUCTS, digest, read_json, z
from .independent_workflow import CONTROLS, compare, source_inventory
from .prospective_confirmation import save_once
from .v3a_dataset import csv_write

MAP_NAMES=("prediction","lower","upper","method_code","controls_b0_b1_b2")
RESULTS="AIRQ_ASTRA_RETROSPECTIVE_FINAL_RESULTS.csv"
UNCERTAINTY="AIRQ_ASTRA_RETROSPECTIVE_UNCERTAINTY.csv"


def close(actual, expected):
    if actual is None or expected is None:
        if actual!=expected:
            raise ValueError("Undefined metric disagrees with independent arithmetic")
    else:
        np.testing.assert_allclose(actual,expected,rtol=2e-9,atol=2e-11)


def independent_check(y,maps,mask,primary,lead,detail):
    """Rebuild point and interval statistics from per-origin weighted sums."""
    pred,lo,hi,_,controls=maps
    scorable=mask.any(axis=(1,2))
    assert detail["support"]["scorable_issues"]==int(scorable.sum())
    assert detail["support"]["observed_cells"]==int(mask.sum())
    if not mask.any():
        assert detail["primary"]["status"]==detail["band"]["status"]=="INCONCLUSIVE"
        return
    n=len(y)
    obs=y[mask].astype(np.float64)
    pred_diff=pred[mask].astype(np.float64)-obs
    model_error=np.dot(pred_diff,pred_diff)
    centered=obs-obs.mean()
    target_ss=np.dot(centered,centered)
    reported=detail["metrics"]
    close(reported["mae"],float(np.abs(pred_diff).sum()/len(obs)))
    close(reported["rmse"],float(np.sqrt(model_error/len(obs))))
    close(reported["mean_error"],float(pred_diff.sum()/len(obs)))
    close(reported["r2"],float(1-model_error/target_ss) if target_ss else None)
    issue_ids=np.nonzero(mask)[0]
    cand=np.bincount(issue_ids,weights=pred_diff*pred_diff,minlength=n)
    for name,label,grid in zip(CONTROLS,("climatology","persistence","damped_persistence"),controls,strict=True):
        error=grid[mask].astype(np.float64)-obs
        loss_by_issue=np.bincount(issue_ids,weights=error*error,minlength=n)
        denominator=loss_by_issue.sum()
        skill=float(1-cand.sum()/denominator) if denominator else None
        close(reported[f"skill_{label}"],skill)
        close(detail["controls"][name]["mae"],float(np.abs(error).sum()/len(obs)))
        close(detail["controls"][name]["rmse"],float(np.sqrt(denominator/len(obs))))
        if name==primary:
            ref=loss_by_issue
            close(reported["primary_skill"],skill)
    support=np.isfinite(lo)&np.isfinite(hi)&mask
    band=detail["band"]
    observed=support.sum(axis=(1,2))
    covered=(support&(y>=lo)&(y<=hi)).sum(axis=(1,2))
    assert band["available_cells"]==int(observed.sum())
    if observed.sum():
        close(band["coverage"],float(covered.sum()/observed.sum()))
        close(band["mean_width"],float((hi[support]-lo[support]).mean()))

    block=max(3,lead//5)
    starts=np.random.default_rng(2023).integers(n-block+1,size=(9999,(n+block-1)//block))
    indices=(starts[:,:,None]+np.arange(block)).reshape(9999,-1)[:,:n]
    if detail["primary"].get("lo") is not None:
        if detail["primary"]["status"]=="EQUALITY" or (detail["primary"]["lo"]==detail["primary"]["hi"]==0
                                                      and np.array_equal(cand,ref)):
            close(detail["primary"]["lo"],0.)
            close(detail["primary"]["hi"],0.)
        else:
            weights=np.zeros((9999,n),dtype=np.float64)
            np.add.at(weights,(np.arange(9999)[:,None],indices),1)
            full=float(1-cand.sum()/ref.sum())
            boot=1-(weights@cand)/(weights@ref)
            right,left=np.quantile(boot,[1-.05/18,.05/18])
            close(detail["primary"]["lo"],2*full-right)
            close(detail["primary"]["hi"],2*full-left)
            status="PASS" if 2*full-right>-.01 else "FAIL" if 2*full-left<-.01 else "INCONCLUSIVE"
            assert detail["primary"]["status"]==status
    if band.get("coverage_lo") is not None:
        samples=covered[indices].sum(axis=1)/observed[indices].sum(axis=1)
        lower,upper=np.quantile(samples,[.025,.975])
        close(band["coverage_lo"],float(lower))
        close(band["coverage_hi"],float(upper))
        assert band["status"]==("PASS" if band["coverage"]>=.85 else "FAIL")


def csv(path,rows):
    csv_write(path,rows,list(dict.fromkeys(k for record in rows for k in record)))


def evaluate(stage,receipts,binding):
    started=perf_counter()
    runner=s.study.frozen_runner
    out=s.RUN/"evaluation"
    sealed_targets={}
    for row in stage.targets:
        key=row["directory"]
        d=stage.work/key
        seal=receipts[key]
        if digest(d/"record.json")!=seal["receipt_sha256"] or digest(d/"arrays.npz")!=seal["arrays_sha256"]:
            raise ValueError(f"A verified target changed before score for {key}")
        with np.load(d/"arrays.npz",allow_pickle=False) as blob:
            sealed_targets[key]=(blob["values"][0],blob["contributor_count"][0])
    forecasts=[]
    for t in stage.issues:
        with np.load(stage.path/t.date().isoformat()/"maps.npz",allow_pickle=False) as blob:
            forecasts.append(tuple(blob[name] for name in MAP_NAMES))
    results,uncertainty,stratified,support=[],[],[],[]
    files=[]
    with threadpool_limits(limits=2):
        for case in stage.spec["cases"]:
            product,lead=case["product"],case["horizon_days"]
            key=dict(product=product,horizon_days=lead,method=case["method"],primary_reference=case["primary_reference"])
            if (product,lead)==runner.EXCLUDED:
                exclusion=dict(**key,primary_status="OUT_OF_SCOPE_WEATHER_DEPENDENT")
                results.append(exclusion)
                uncertainty.append(exclusion.copy())
                continue
            picked=[runner.gas_row(product,runner.target_window(t,lead)[0]) for t in stage.issues]
            y,n=map(np.stack,zip(*(sealed_targets[row["directory"]] for row in picked)))
            j,k=PRODUCTS.index(product),runner.LEADS.index(lead)
            maps=tuple(np.stack([m[l][j,k] if l<4 else m[l][:,j,k] for m in forecasts]) for l in range(5))
            maps=(*maps[:4],np.moveaxis(maps[4],0,1))
            mask=np.isfinite(y)&stage.domain
            point=case["primary_reference"]
            method=case["method"]
            pred,lower,upper,_,controls=maps
            evidence=out/"cases"/f"{product}_{lead:03d}.json"
            tags=[dict(key,target_start_utc=row["start"],target_end_exclusive_utc=row["end"],
                       issue_utc=z(t),season=season(t+timedelta(days=lead-2.5)),valid_cells=int(use.sum()),
                       missing_cells=int(stage.domain.sum()-use.sum()),
                       signed_negative_cells=int((values[use]<0).sum()),exact_zero_cells=int((values[use]==0).sum()),
                       fully_missing=not bool(use.any()),unresolved=False)
                  for t,row,values,use in zip(stage.issues,picked,y,mask,strict=True)]
            if evidence.exists():
                sealed=read_json(evidence)
                if sealed["binding"]!=binding or sealed["case"]!=key or sealed["issue_support"]!=tags:
                    raise ValueError("Saved case evidence does not match the sealed scoring run")
                detail=sealed["detail"]
            else:
                detail=metrics.evaluate_case(y,n,maps,point,method,stage.issues,lead,stage.domain)
                detail["support"]["unresolved_issues"]=0
                enrich_strata(detail,y,pred,controls,mask,point,tags,picked,stage.ledger,lower,upper)
                save_once(evidence,dict(binding=binding,case=key,detail=detail,issue_support=tags))
            independent_check(y,maps,mask,point,lead,detail)
            files.append(evidence)
            primary=detail["primary"]
            band=detail["band"]
            obs={k:v for k,v in detail["support"].items() if k!="empty_issue_dates"}
            results.append(dict(**key,**detail["metrics"],**obs,primary_status=primary["status"],
                primary_improvement_verified=primary["status"]=="PASS" and primary.get("lo",0)>0,
                **{f"{control}_{metric}":item.get(metric) for control,item in detail["controls"].items()
                   for metric in ("mae","rmse","r2")}))
            uncertainty.append(dict(**key,**obs,primary_status=primary["status"],paired_skill=detail["metrics"].get("primary_skill"),
                paired_skill_lo=primary.get("lo"),paired_skill_hi=primary.get("hi"),primary_reason=primary.get("reason"),
                block_length_issues=max(3,lead//5),bootstrap_draws=9999,
                interval_status=band["status"],interval_coverage=band["coverage"],
                interval_coverage_lo=band.get("coverage_lo"),interval_coverage_hi=band.get("coverage_hi"),
                interval_mean_width=band.get("mean_width"),interval_available_cells=band["available_cells"],
                interval_available_fraction=band["available_cells"]/obs["observed_cells"] if obs["observed_cells"] else None,
                interval_supported_blocks=band.get("supported_temporal_blocks",0),coverage_threshold=.85,
                nominal_calibration_target=.90))
            stratified.extend(dict(**key,**x) for x in detail["strata"])
            support.extend(tags)
    if len(results)!=len(stage.spec["cases"]) or len(support)!=(len(results)-1)*len(stage.issues):
        raise ValueError("Final scoring table omitted registered cases or issue slots")
    for name,data in ((RESULTS,results),(UNCERTAINTY,uncertainty),
                      ("stratified_diagnostics.csv",stratified),("issue_support.csv",support)):
        csv(out/name,data)
        files.append(out/name)
    profile=out/"scoring_profile.json"
    if not profile.exists():
        save_once(profile,dict(scoring_and_arithmetic_verification_seconds=round(perf_counter()-started,3),
                              evaluated_cases=len(results)-1,arithmetic_checks_passed=len(results)-1))
    files.append(profile)
    return {path.relative_to(out).as_posix():digest(path) for path in files}


def season(mid):
    return ("DJF","MAM","JJA","SON")[mid.month%12//3]


def enrich_strata(detail,y,pred,controls,mask,primary,tags,picked,ledger,lower,upper):
    # Add exact scheduled support to season/year strata and frozen processor-roster slices.
    groups={}
    for i,(tag,row) in enumerate(zip(tags,picked,strict=True)):
        versions=source_inventory(ledger,row)["processor_versions"]
        year=tag["target_start_utc"][:4]
        for label in ("season_"+tag["season"],"processor_"+"+".join(sorted(versions)),"target_start_year_"+year):
            groups.setdefault(label,[]).append(i)
    retained={item["slice"]:item for item in detail["strata"]}
    for label,indices in groups.items():
        use=mask[indices]
        entry=retained.get(label)
        if entry is None:
            entry=dict(slice=label)
            if use.any():
                entry.update(compare(y[indices],pred[indices],tuple(controls[:,indices]),
                                     controls[CONTROLS.index(primary),indices],use))
            detail["strata"].append(entry)
        obs=y[indices][use].astype(np.float64)
        observed=int(use.any(axis=(1,2)).sum())
        band=use&np.isfinite(lower[indices])&np.isfinite(upper[indices])
        entry.update(scheduled_issues=len(indices),scorable_issues=observed,missing_issues=len(indices)-observed,
                     observed_target_mean=float(obs.mean()) if len(obs) else None,
                     observed_target_sd=float(obs.std()) if len(obs) else None,
                     observed_negative_fraction=float((obs<0).mean()) if len(obs) else None,
                     band_cells=int(band.sum()),band_coverage=float(
                         ((y[indices]>=lower[indices])&(y[indices]<=upper[indices])&band).sum()/band.sum())
                         if band.any() else None)
