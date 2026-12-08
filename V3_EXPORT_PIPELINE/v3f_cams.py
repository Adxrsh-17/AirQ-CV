"""Bounded ADS catalogue, issue-time coverage and request-cost audit for CAMS SO2."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, time, timedelta
import json
from time import perf_counter
from urllib.parse import urlparse

import numpy as np
import requests

from .contract import ROOT, digest, read_json, utc
from .v3a_dataset import atomic, csv_write
from .v3a_multiyear_baselines import csv_rows
from .v3a_residual import PROTOCOL, verify_seals
from .v3d_gfs_source import OUT as V3D
from .v3d_weather import fingerprint
from .v3e_source import OUT as V3E, save

CONFIG = ROOT/"V3F_EXPERIMENT_CONFIG.json"
OUT = ROOT/"experiments/V3F_CAMS_SO2_20261126"
ADS = "ads.atmosphere.copernicus.eu"


def preflight():
    config = read_json(CONFIG)
    if ((config["product"],config["folds"],config["horizon_hours"])!=("SO2",["fold_2022","fold_2023"],120) or
            any(config[k] for k in ("development_2024_access","final_access","neural_training"))):
        raise ValueError("CAMS audit scope exceeds the locked chronology")
    registry = read_json(ROOT/"V3A_EXPERIMENT_REGISTRY.json")
    prior = registry["v3e_atmospheric"]
    sealed = {ROOT/p:h for p,h in read_json(V3E/"plan.json")["inputs"].items()}
    sealed.update({ROOT/"V3E_EXPERIMENT_CONFIG.json":prior["config_sha256"],
                   ROOT/"V3E_EXPERIMENT_RESULTS.csv":prior["results_sha256"],
                   V3E/"acquisition.json":prior["acquisition_sha256"]})
    for path in (ROOT/"V3E_RESEARCH_DECISION.md",ROOT/"V3E_ATMOSPHERIC_ANALYSIS.md",ROOT/"V3_DATASET_CONTRACT.md",
                 ROOT/"V3_EXPORT_PIPELINE/pilot.json",V3E/"plan.json",V3E/"run_receipt.json"):
        sealed[path] = digest(path)
    verify_seals(sealed)
    gas = read_json(ROOT/"V3_EXPORT_PIPELINE/pilot.json")["s5p"]["SO2"]
    if (gas["collection"],gas["band"],gas["units"]) != ("COPERNICUS/S5P/OFFL/L3_SO2","SO2_column_number_density","mol m-2"):
        raise ValueError("Frozen SO2 target identity differs")
    protocol = read_json(PROTOCOL)
    if (protocol["authorized_final_access"] or protocol["target_interval"]!="[issue+horizon-5d, issue+horizon)"):
        raise ValueError("Frozen target interval differs")
    epoch = utc(protocol["archive_start_utc"])
    schedule = [utc(d) for d in read_json(V3D/"schedule.json")["issues"]]
    prior_metrics = csv_rows(V3D/"metrics.csv")
    cohorts = {}
    for fold in (f for f in protocol["folds"] if f["id"] in config["folds"]):
        start = utc(fold["outer_fit_cutoff_utc"])
        end = utc(fold["outer_validation_end_exclusive_utc"])
        issues = [i for i in schedule if start<=i and i+timedelta(hours=120)<=end]
        idx = np.asarray([(i-epoch)//timedelta(days=5) for i in issues],dtype=np.int64)
        if any(i!=epoch+timedelta(days=5*int(k)) or i.year>=2024 for k,i in zip(idx,issues,strict=True)):
            raise ValueError("Forecast issue is not anchored to the locked cadence")
        row = next(r for r in prior_metrics if r["fold"]==fold["id"] and r["product"]=="SO2" and
                   r["scope"]=="original_delivery_evidenced" and r["season"]=="all" and
                   r["method"]=="lagged_era5_gfs" and r["reference"]=="B3")
        if fingerprint(idx)!=row["issue_sha256"] or len(issues)!=int(row["n_origins"]):
            raise ValueError("Archived issue identifiers do not replay V3D")
        cohorts[fold["id"]] = dict(issues=[i.isoformat() for i in issues],issue_sha256=row["issue_sha256"],
                                   mask_sha256=row["mask_sha256"],valid_target_cells=int(row["n_cells"]))
    for issue in config["pilot_issues"]:
        if not any(i.date().isoformat()==issue for i in schedule):
            raise ValueError("Pilot issue is outside the sealed development schedule")
    plan = dict(config_sha256=digest(CONFIG),inputs={str(p.relative_to(ROOT)):h for p,h in sealed.items()},
                cohorts=cohorts,target=gas,development_2024_access=False,final_access=False)
    path = OUT/"input_seal.json"
    if path.exists() and read_json(path)!=plan:
        raise ValueError("Previous V3F preflight differs")
    save(path,plan)
    atomic(OUT/CONFIG.name,CONFIG.read_text(encoding="utf-8"))
    return config,plan


def collect(url, limit, inputs=None):
    parsed = urlparse(url)
    if parsed.scheme!="https" or parsed.hostname not in (ADS,"object-store.os-api.cci2.ecmwf.int"):
        raise ValueError("Unexpected catalogue host")
    start = perf_counter()
    method = "GET" if inputs is None else "POST"
    opts = {} if inputs is None else {"json":{"inputs":inputs}}
    with requests.request(method,url,timeout=(8,20),stream=True,allow_redirects=False,**opts) as r:
        body = bytearray()
        for chunk in r.iter_content(32768):
            body.extend(chunk)
            if len(body)>limit:
                raise ValueError("Metadata response exceeded its bounded budget")
        receipt = dict(url=url,method=method,status=r.status_code,bytes=len(body),
                       response_date=r.headers.get("Date"),etag=r.headers.get("ETag"),seconds=perf_counter()-start)
        return receipt,bytes(body)


def fetch(key,url,limit):
    receipt,body = collect(url,limit)
    if receipt["status"]!=200:
        raise ValueError(f"Required {key} metadata returned HTTP {receipt['status']}")
    result = json.loads(body)
    path = OUT/f"ads_{key}.json"
    path.write_bytes(body)
    receipt["sha256"] = digest(path)
    return result,receipt


def advertised(constraints, day, clock, variable, product_type):
    """Select date-, cycle-, type- and variable-specific advertised lead hours."""
    result = set()
    for row in constraints:
        if (variable not in row.get("variable",[]) or product_type not in row.get("type",[]) or
                clock not in row.get("time",[])):
            continue
        for dates in row["date"]:
            first, _, last = dates.partition("/")
            if date.fromisoformat(first)<=day<=date.fromisoformat(last or first):
                result.update(int(hour) for hour in row.get("leadtime_hour",[]))
    return sorted(result)


def coverage(issue, duration, leads, latency, margin):
    """Compute viable coverage from a single vintage without future stitching."""
    if issue.hour or issue.minute or issue.second or issue.microsecond or issue.year>=2024:
        raise ValueError("Issue is outside the fixed pre-2024 midnight schedule")
    records = []
    for offset in (-1,0):
        cycle_day = issue.date()+timedelta(days=offset)
        for clock,dissemination in latency.items():
            cycle = datetime.combine(cycle_day,time.fromisoformat(clock),UTC)
            release = datetime.combine(cycle_day,time.fromisoformat(dissemination),UTC)
            if release<cycle:
                raise ValueError("Dissemination schedule precedes cycle")
            hour = int((issue-cycle).total_seconds()//3600)
            steps = leads(cycle_day,clock)
            available = cycle<=issue and release<=issue-timedelta(minutes=margin)
            contiguous = 0
            if hour>=0 and hour in steps:
                for expected in range(hour+1,hour+duration+1):
                    if expected not in steps:
                        break
                    contiguous += 1
            records.append(dict(cycle=cycle.isoformat(),scheduled_release=release.isoformat(),schedule_eligible=available,
                                catalog_step_count=len(steps),catalog_max_lead=max(steps,default=None),
                                required_end_lead=hour+duration if cycle<=issue else None,
                                contiguous_hours=contiguous))
    eligible = [r for r in records if r["schedule_eligible"] and r["catalog_step_count"]]
    best = max(eligible,key=lambda r:(r["contiguous_hours"],r["cycle"]),default=None)
    offered = best["contiguous_hours"] if best else 0
    return dict(issue=issue.isoformat(),covered_hours=offered,uncovered_hours=duration-offered,
                scheduled_full_window=offered==duration,historical_delivery_verified=False,best=best,alternatives=records)


def request_inputs(config,cycle_text,lead):
    cycle = utc(cycle_text)
    day = cycle.date().isoformat()
    return dict(variable=[config["source_variable"]],date=f"{day}/{day}",time=[cycle.strftime("%H:%M")],
                type=[config["forecast_type"]],leadtime_hour=[str(lead)],data_format="grib",area=config["pilot_area_nwse"])


def estimate_jobs(url,config,pilot):
    sample = next(row for row in pilot if row["issue"].startswith("2022"))
    best = sample["best"]
    if best is None or config["budget"]["max_costing_checks"]!=2:
        raise ValueError("Unexpected costing probe scope")
    leads = {"advertised":best["catalog_max_lead"],"required":best["required_end_lead"]}
    result = {}
    for label,lead in leads.items():
        inputs = request_inputs(config,best["cycle"],lead)
        try:
            receipt,body = collect(url,32768,inputs)
            try:
                detail = json.loads(body)
            except (TypeError,ValueError):
                detail = {}
        except (requests.RequestException,ValueError) as exc:
            receipt = dict(status=type(exc).__name__,bytes=0,seconds=None)
            detail = {}
        result[label] = dict(lead=lead,inputs=inputs,reply=detail,**receipt)
    return result


def main():
    start = perf_counter()
    config,plan = preflight()
    limit = config["budget"]["max_catalogue_bytes_per_document"]
    collection, main_receipt = fetch("collection",config["catalogue"],limit)
    links = {item["rel"]:item["href"] for item in collection["links"]}
    if ("atmospheric-composition-forecasts" not in collection["id"] or
            not main_receipt["url"].endswith(collection["id"])):
        raise ValueError("Unexpected ADS composition source")
    roles = ("constraints","form","retrieve")
    with ThreadPoolExecutor(len(roles)) as pool:
        response = dict(zip(roles,pool.map(lambda role:fetch(role,links[role],limit),roles),strict=True))
    constraints = response["constraints"][0]
    if config["source_variable"] not in {v for group in constraints for v in group.get("variable",[])}:
        raise ValueError("ADS catalogue no longer includes the declared SO2 parameter")
    def forecast_leads(d,clock):
        return advertised(constraints,d,clock,config["source_variable"],config["forecast_type"])
    def inspect(issue):
        return coverage(issue,config["horizon_hours"],forecast_leads,config["documented_dissemination"],
                        config["minimum_delivery_margin_minutes"])
    pilot = [inspect(utc(day+"T00:00:00Z")) for day in config["pilot_issues"]]
    vintages = {fold:[inspect(utc(issue)) for issue in data["issues"]] for fold,data in plan["cohorts"].items()}
    costing = estimate_jobs(links["costing_api"],config,pilot)
    save(OUT/"coverage.json",dict(pilot=pilot,folds=vintages))
    save(OUT/"costing.json",costing)
    inventories = {"collection":main_receipt,**{k:v[1] for k,v in response.items()}}
    full_window = any(q["scheduled_full_window"] for rows in vintages.values() for q in rows)
    gate = "NEEDS_PER_CYCLE_DELIVERY_EVIDENCE" if full_window else "STOPPED_NO_CAUSAL_FULL_WINDOW"
    verify_seals({ROOT/p:h for p,h in plan["inputs"].items()})
    receipt = dict(status=gate,scope="CATALOGUE_AND_REQUEST_PREFLIGHT",config_sha256=digest(CONFIG),input_sha256=digest(OUT/"input_seal.json"),
                   coverage_sha256=digest(OUT/"coverage.json"),costing_sha256=digest(OUT/"costing.json"),ads=inventories,
                   predecessor_seals=len(plan["inputs"]),seconds=perf_counter()-start,
                   grid_payloads_downloaded=0,grid_payload_bytes=0,fit_jobs=0,target_payload_access=False,
                   development_2024_access=False,final_access=False,neural_training=False)
    save(OUT/"receipt.json",receipt)
    save(OUT/"outputs/metrics/data_audit.json",receipt)
    atomic(OUT/"outputs/logs/data_audit.md",
           f"# V3F source audit\n\nThe SO₂ catalogue preflight returned {gate}. No target or CAMS raster payload was read.\n")
    print(gate,len(pilot),sum(map(len,vintages.values())),[q["covered_hours"] for q in pilot],flush=True)


if __name__=="__main__":
    main()
