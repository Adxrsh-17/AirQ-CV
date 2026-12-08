"""Recover V6.3 fitting support on the sealed 2024/2025 development panel."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import UTC, datetime
import json
from time import perf_counter

import numpy as np

from .contract import digest, utc
from .v6_observation_evidence import PM, cache_index, hour_sets
from .v6_recovery_sources import CACHE, OUT, chemistry_issue, sealed
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import BoundedCache, HOUR
from .v6_uk_acquire import OUT as V63, PROTOCOL as V63_PROTOCOL, config, daily_gefs
from .v6_uk_benchmark import METHODS, assemble, out_of_fold, read_defra_pm25, records, tables


def choose_earliest_by_month(origins, observations):
    selected, support = {}, []
    for issue in sorted(origins):
        counts = [sum(PM in series.get(issue+(offset+j)*HOUR,{}) for j in range(1,25))
                  for series in observations.values() for offset in (0,24,48)]
        good = bool(counts) and all(count>=18 for count in counts)
        support.append(dict(issue_utc=issue.isoformat(), minimum_valid_hours=min(counts), all_sites_leads_eligible=good))
        if good:
            selected.setdefault(issue.month,issue)
    return list(selected.values()), support


def recover_numeric(row):
    return dict(row, year=int(row["year"]), month=int(row["month"]), lead=int(row["lead"]), paired=int(row["paired"]),
                pm25=float(row["pm25"]) if row["pm25"] else None,
                raw_gefs=float(row["raw_gefs"]) if row["raw_gefs"] else None)


def anomalies(rows):
    results=[]
    for year in ("pooled",2024,2025):
        for lead in ("all",24,48,72):
            eligible=[r for r in rows if year in ("pooled",r["year"]) and lead in ("all",r["lead"])]
            y = np.array([r["pm25"]-r["climatology"] for r in eligible])
            for method in METHODS:
                p = np.array([r[method]-r["climatology"] for r in eligible])
                tss = float(sum((y-y.mean())**2))
                results.append(dict(year=year,lead=lead,method=method,n=len(y),
                    anomaly_R2=1-float(sum((p-y)**2))/tss if tss else None,
                    anomaly_correlation=float(np.corrcoef(p,y)[0,1]) if p.std()>0 and y.std()>0 else None))
    return results


def run():
    started=perf_counter()
    recovery, seal = sealed("UK_RECOVERY_PROTOCOL.json")
    scope=deepcopy(config())
    if recovery["based_on_sha256"] != digest(V63_PROTOCOL):
        raise ValueError("Parent protocol changed")
    original = json.loads((V63/"uk_registered_support_audit.json").read_bytes())
    origins=[datetime(2022,m,d,tzinfo=UTC) for m in range(1,13) for d in range(3,8)]
    targets, source_receipts = {}, []
    source_index = cache_index(CACHE/"observations")
    for site in scope["sites"]:
        url=f"https://uk-air.defra.gov.uk/datastore/data_files/site_data/{site['id']}_2022.csv?v=1"
        file, receipt=next((p,r) for p,r in source_index.values() if r["url"]==url)
        if digest(file)!=receipt["sha256"]:
            raise ValueError("Damaged Defra source cache")
        (targets[site["id"]],_,_),_,_ = read_defra_pm25(file.read_bytes(),site,hour_sets(origins))
        source_receipts.append(dict(site=site["id"],url=url,sha256=receipt["sha256"],body_bytes=file.stat().st_size))
    selected, support = choose_earliest_by_month(origins, targets)
    required=max(r["minimum"]-r["eligible_train_rows"] for r in original["failures"])
    if (len(selected)!=required or recovery["max_new_issues"]!=required or
            [t.date().isoformat() for t in selected]!=recovery["additional_issue_days"]):
        raise ValueError("Minimum recovery schedule does not match the sealed scope")
    write_csv(OUT/"UK_2022_COVERAGE_SCREEN.csv",support)
    write_csv(OUT/"UK_2022_DEFRA_SOURCE_RECEIPTS.csv",source_receipts)
    cache=BoundedCache(CACHE/"uk_gefs",recovery["max_forecast_body_bytes"],timeout=18)
    def acquire(issue):
        try:
            return chemistry_issue(cache,cache,issue,range(6,79,6),scope["sites"],seal,CACHE/"uk_issues")
        except (OSError,ValueError,KeyError) as error:
            return dict(issue_utc=issue.isoformat(),error=str(error)[:240])
    with ThreadPoolExecutor(8) as pool:
        receipts=list(pool.map(acquire,selected))
    write_json(OUT/"UK_ADDED_FORECAST_RECEIPTS.json",receipts)
    if any("error" in row for row in receipts):
        raise ValueError("At least one frozen recovery cycle is unavailable; retry cache before changing scope")
    forecast={}
    for receipt in receipts:
        forecast[receipt["issue_utc"]]=dict(cycle_utc=receipt["cycle_utc"],inventory_sha256=receipt["catalogue_sha256"],
            points={s["id"]:{str(h):daily_gefs([receipt["values"][str(k)][s["id"]] for k in range(h-18,h+7,6)])
                    for h in (24,48,72)} for s in scope["sites"]})
    pm25={(s,2022):{t:row.get(PM) for t,row in series.items()} for s,series in targets.items()}
    extra=assemble(scope,selected,forecast,pm25,{})
    if len(extra)!=99 or any(not r["paired"] for r in extra):
        raise ValueError("The training addition failed to recover all site/lead windows")
    old=[recover_numeric(r) for r in records(V63/"AIRQ_ASTRA_V6_3_UK_DATASET_MANIFEST.csv")]
    for fold in scope["folds"]:
        fold["fit_years"]=[2022,*fold["fit_years"]]
    scores, coefficients, counts=out_of_fold(scope,extra+old)
    matches={(r["site"],r["issue_utc"],r["lead"]):r["pm25"] for r in old if r["year"]>=2024 and r["paired"]}
    if {(r["site"],r["issue_utc"],r["lead"]):r["pm25"] for r in scores}!=matches:
        raise ValueError("Changed the sealed development targets or masks")
    metrics,intervals,diagnostics=tables(scores)
    for name,rows in (("UK_2022_TRAINING_MANIFEST",extra),("UK_RECOVERY_PREDICTIONS",scores),
        ("UK_RECOVERY_METRICS",metrics),("UK_RECOVERY_UNCERTAINTY",intervals),
        ("UK_RECOVERY_DIAGNOSTICS",diagnostics),("UK_RECOVERY_ANOMALIES",anomalies(scores))):
        write_csv(OUT/(name+".csv"),rows)
    write_json(OUT/"UK_RECOVERY_COEFFICIENTS.json",coefficients)
    status=dict(status="COMPLETED_DEVELOPMENT",required_additional_issues=required,eligible_screen_issues=sum(r["all_sites_leads_eligible"] for r in support),
                added_rows=len(extra),validation_rows=len(scores),forecast_bytes=cache.received,
                target_bytes=sum(r["body_bytes"] for r in source_receipts),seconds=perf_counter()-started,original_failure_preserved=not original["passed"],
                support=counts, protocol_sha256=seal)
    write_json(OUT/"UK_RECOVERY_EXECUTION.json",status)
    print(json.dumps(status))


if __name__=="__main__":
    run()
