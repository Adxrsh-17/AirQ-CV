"""Verify V6.3 original-object seals, matched support and reported benchmark metrics."""

from collections import defaultdict
from datetime import timedelta
import json
import math
import os
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree as ET

from .contract import ROOT, digest, utc
from .v6_observation_evidence import OUT as PREVIOUS, cache_index
from .v6_surface_pilot import write_json
from .v6_surface_sources import HOUR
from .v6_uk_acquire import CACHE, OUT, PROTOCOL, config, schedule
from .v6_uk_benchmark import records


def verify_sources(scope):
    started=perf_counter()
    staged=json.loads((OUT/"uk_full_issue_receipts.json").read_text(encoding="utf-8"))
    if {r["issue_utc"] for r in staged}!={t.isoformat() for t in schedule(scope)}:
        raise ValueError("Missing or extra registered issues")
    index=cache_index(CACHE/"objects")
    checked={}
    decoded=[row for row in staged if row["status"]=="VERIFIED_COMPLETE"]
    for row in decoded:
        issue,cycle=utc(row["issue_utc"]),utc(row["cycle_utc"])
        if (issue-cycle)!=6*HOUR or row["scope_sha256"]!=digest(PROTOCOL):
            raise ValueError("Forecast custody and timing no longer match preregistration")
        inv,receipt=index[row["inventory_sha256"]]
        if digest(inv)!=row["inventory_sha256"] or receipt["url"]!=row["inventory_url"]:
            raise ValueError("Original catalogue provenance diverged")
        field_entries=ET.fromstring(inv.read_bytes()).findall("{*}Contents")
        locators={z.findtext("{*}Key"):z for z in field_entries}
        if set(map(int,row["leads"]))!=set(range(6,79,6)):
            raise ValueError("Missing registered nodes")
        for lead,part in row["leads"].items():
            when=utc(part["public_object_last_modified_utc"])
            if not cycle<=when<=issue-timedelta(minutes=15) or utc(part["valid_utc"])!=cycle+int(lead)*HOUR:
                raise ValueError("Ineligible weather model lead or delivery")
            key=part["url"].removeprefix(scope["chemistry"]["archive"])
            original,sidecar=locators[key],locators[key+".idx"]
            if original.findtext("{*}ETag")!=part["object_etag"] or sidecar.findtext("{*}ETag")!=part["index_etag"]:
                raise ValueError("Receipt object ETag changed")
            if utc(original.findtext("{*}LastModified"))!=when or utc(sidecar.findtext("{*}LastModified"))>issue-timedelta(minutes=15):
                raise ValueError("Original sidecar was not issue-eligible")
            for field,target in (("message_sha256",part["url"]),("index_sha256",part["url"]+".idx")):
                sha=part[field]
                path,rec=index[sha]
                if rec["url"]!=target or (sha not in checked and (digest(path)!=sha or path.stat().st_size!=rec["bytes_received"])):
                    raise ValueError("Changed pinned forecast bytes")
                checked[sha]=rec["bytes_received"]
    n_observations=0
    available={**cache_index(PREVIOUS/"cache"),**cache_index(CACHE/"observations")}
    for row in records(OUT/"uk_target_source_manifest.csv"):
        path,receipt=available[row["sha256"]]
        if receipt["url"]!=row["asset_url"] or digest(path)!=row["sha256"]:
            raise ValueError("Changed ratified observation source")
        n_observations+=1
    return dict(verified_complete_issues=len(decoded),forecast_index_and_grib_hashes=len(checked),
                chemistry_catalogue_receipts_verified=len(decoded),ratified_defra_source_hashes_verified=n_observations,
                verified_msg_and_index_body_bytes=sum(checked.values()),seconds=perf_counter()-started)


def independently_verify_scores():
    view=records(OUT/"uk_development_predictions.csv")
    raw=records(OUT/"AIRQ_ASTRA_V6_3_UK_DATASET_MANIFEST.csv")
    fused={(r["site"],r["issue_utc"],r["lead"]):r for r in raw}
    if len(fused)!=1620 or len(view)!=len({(r["site"],r["issue_utc"],r["lead"]) for r in view}):
        raise ValueError("Repeated or missing site-issue-lead support")
    if len(view)!=sum(r["paired"]=="1" and r["year"] in ("2024","2025") for r in raw):
        raise ValueError("Model scoring did not preserve matched validation rows")
    for r in view:
        source=fused[r["site"],r["issue_utc"],r["lead"]]
        if (any(source[col]!=r[col] for col in ("pm25","raw_gefs","operational_monitor_history_mask"))
                or r["year"] not in ("2024","2025") or source["paired"]!="1"):
            raise ValueError("Unexpected targets or input surface support")
    fit=json.loads((OUT/"uk_frozen_development_coefficients.json").read_text(encoding="utf-8"))
    if len(fit)!=6 or any(utc(c["train_end"]).year>=c["validation_year"] for c in fit):
        raise ValueError("Training time leaked")
    results=records(OUT/"AIRQ_ASTRA_V6_3_UK_BENCHMARK_RESULTS.csv")
    squared_errors={}
    for row in results:
        data=[r for r in view if (row["year"]=="pooled" or r["year"]==row["year"]) and
            (row["lead"]=="all" or r["lead"]==row["lead"])]
        name=row["method"]
        obs=[float(r["pm25"]) for r in data]; pred=[float(r[name]) for r in data]
        err=[p-y for p,y in zip(pred,obs,strict=True)]
        n=len(obs)
        if int(row["n_rows"])!=n:
            raise ValueError("Metric denominator changed")
        sse=math.fsum(x*x for x in err)
        squared_errors[row["year"],row["lead"],name]=sse
        rmse=math.sqrt(sse/n)
        mae=math.fsum(map(abs,err))/n
        bias=math.fsum(err)/n
        mean=math.fsum(obs)/n
        pooled=1-sse/math.fsum((y-mean)**2 for y in obs)
        groups=defaultdict(list)
        event=[0,0,0,0]
        for point, y, p in zip(data,obs,pred,strict=True):
            groups[point["site"]].append((y,p))
            limit=float(point["station_train_p90"])
            event[2*(y<limit)+(p<limit)]+=1
        within_sse=within_tss=0.
        for group in groups.values():
            obs_mean=math.fsum(y for y,_ in group)/len(group)
            err_mean=math.fsum(p-y for y,p in group)/len(group)
            within_sse+=math.fsum((p-y-err_mean)**2 for y,p in group)
            within_tss+=math.fsum((y-obs_mean)**2 for y,_ in group)
        if any(not math.isclose(float(row[k]),v,abs_tol=1e-10) for k,v in (
            ("RMSE",rmse),("MAE",mae),("bias",bias),("pooled_R2",pooled),
            ("within_site_R2",1-within_sse/within_tss))):
            raise ValueError("Independent metric recomputation differed")
        if event!=[int(row[key]) for key in ("hits","misses","false_alarms","correct_negatives")]:
            raise ValueError("Independent event counts differed")
    intervals=records(OUT/"AIRQ_ASTRA_V6_3_UK_PAIRED_UNCERTAINTY.csv")
    for row in intervals:
        group=(row["year"],row["lead"])
        skill=1-squared_errors[*group,row["model"]]/squared_errors[*group,row["reference"]]
        if (not math.isclose(float(row["mse_skill"]),skill,abs_tol=1e-10)
                or not float(row["skill_lower"])<=float(row["skill_upper"])):
            raise ValueError("Paired point skill or interval bounds differed")
    return dict(metrics_recomputed=len(results),development_validation_rows_verified=len(view),
                paired_skill_rows_recomputed=len(intervals),training_cutoffs_verified=len(fit))


def verify_blocked_panel(scope, execution):
    rows=records(OUT/"AIRQ_ASTRA_V6_3_UK_DATASET_MANIFEST.csv")
    expected={(i.isoformat(),s["id"],str(h)) for i in schedule(scope) for s in scope["sites"]
              for h in scope["dates"]["lead_hours"]}
    actual={(r["issue_utc"],r["site"],r["lead"]) for r in rows}
    if len(rows)!=len(actual) or expected!=actual:
        raise ValueError("Registered site-issue-lead support changed")
    for row in rows:
        issue,stop=utc(row["issue_utc"]),utc(row["end_exclusive_utc"])
        target_ok=int(row["ratified_hours"])>=scope["targets"]["minimum_ratified_finite_count"]
        forecast_ok=bool(row["raw_gefs"]) and math.isfinite(float(row["raw_gefs"]))
        if (stop!=issue+int(row["lead"])*HOUR or utc(row["start_utc"])!=stop-24*HOUR
                or target_ok!=bool(row["pm25"]) or forecast_ok!=(row["forecast_valid"]=="1")
                or row["paired"]!=str(int(target_ok and forecast_ok)) or row["operational_monitor_history_mask"]!="0"):
            raise ValueError("Support mask or interval is inconsistent")
    declared=json.loads((OUT/"uk_registered_support_audit.json").read_text(encoding="utf-8"))
    for fit in declared["site_lead_fit_support"]:
        fold=next(x for x in scope["folds"] if x["validate"]==fit["validation_year"])
        n=sum(r["paired"]=="1" and int(r["year"]) in fold["fit_years"] and r["site"]==fit["site"]
              and int(r["lead"])==fit["lead"] for r in rows)
        if n!=fit["eligible_train_rows"] or fit["minimum"]!=scope["support"]["minimum_fit_rows_per_site_lead"]:
            raise ValueError("Registered fitting counts differed")
    failures=[r for r in declared["site_lead_fit_support"] if r["eligible_train_rows"]<r["minimum"]]
    score_files=["AIRQ_ASTRA_V6_3_UK_BENCHMARK_RESULTS.csv","AIRQ_ASTRA_V6_3_UK_PAIRED_UNCERTAINTY.csv",
                 "uk_development_predictions.csv","uk_frozen_development_coefficients.json"]
    if (declared["passed"] or not failures or execution["model_fits"]!=0 or execution["scored_rows"]!=0
            or any((OUT/name).exists() for name in score_files)):
        raise ValueError("Stopped execution did not preserve the gate")
    return dict(status=execution["status"],manifest_rows_verified=len(rows),
                train_support_cells_verified=len(declared["site_lead_fit_support"]),
                confirmed_site_lead_failures=failures,model_fits=0,scored_rows=0)


def ancestors():
    registry=json.loads((ROOT/"V3A_EXPERIMENT_REGISTRY.json").read_text(encoding="utf-8"))
    count=0
    for key in ("v6_scientific_research","v6_surface_pm25_feasibility","v6_2_observation_evidence"):
        entry=registry[key]
        for p,wanted in entry["artifacts_sha256"].items():
            path=ROOT/entry["run"]/p if key=="v6_scientific_research" else ROOT/p
            if digest(path)!=wanted: raise ValueError(f"Ancestor integrity differs for {p}")
            count+=1
    release=Path(os.environ["LOCALAPPDATA"])/"AirQAstra/SingleAnalystRetrospective-20261130/experiments/AIRQ_ASTRA_SUBMISSION_20261201"
    manifest=release/"AIRQ_ASTRA_FINAL_ARTIFACT_MANIFEST.json"
    if digest(manifest)!="6853a7b04e524cd7182311d34cc87f621add1b08fa60f867f6d75b1316484cb6":
        raise ValueError("V5.2 release manifest mismatch")
    receipts=json.loads(manifest.read_bytes())["files"]
    for path,item in receipts.items():
        if digest(release/path)!=item["sha256"]:
            raise ValueError(f"V5.2 payload mismatch {path}")
    return dict(v5_2_release_hashes_verified=len(receipts),prior_v6_sealed_artifacts_verified=count)


def run():
    scope=config()
    execution=json.loads((OUT/"uk_benchmark_execution.json").read_text(encoding="utf-8"))
    benchmark=(verify_blocked_panel(scope,execution) if execution["status"]=="BLOCKED_BEFORE_FIT_BY_REGISTERED_SUPPORT"
               else independently_verify_scores())
    report=dict(scope_sha256=digest(PROTOCOL),ancestors=ancestors(),sources=verify_sources(scope),
                benchmark=benchmark,independent_geographic_or_prospective_cohort_access=False)
    for subdir,summary,field in (("india","india_princeton_recovery.json","workbook_sha256"),
                                ("india_alternative","india_cupig_availability.json","campaign_archive_sha256")):
        expected=json.loads((OUT/summary).read_text(encoding="utf-8"))[field]
        path,_=cache_index(CACHE/subdir)[expected]
        if digest(path)!=expected:
            raise ValueError("India source archive integrity differs")
    report["india_data_sources_verified"]=2
    write_json(OUT/"AIRQ_ASTRA_V6_3_INTEGRITY_VERIFICATION.json",report)
    print(json.dumps(report))


if __name__=="__main__":
    run()
