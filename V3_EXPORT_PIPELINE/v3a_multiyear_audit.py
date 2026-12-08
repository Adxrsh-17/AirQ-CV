"""Verify the retrospective pilot and measure multiyear archive coverage with the V3A reader."""

import argparse
from collections import Counter
from datetime import timedelta
import json

import numpy as np

from .contract import PRODUCTS, ROOT, digest, read_json, utc, z
from .v3a_baselines import issues, train_labels
from .v3a_dataset import HORIZONS, MANIFEST_FIELDS, atomic, csv_write, forecast_pairs, histories, read_archive
from .v3a_multiyear import PILOT, RUN, location, preflight


def audit_pilot():
    data = read_archive(PILOT)
    plan, dates, rows = (data[key] for key in ("plan", "dates", "rows"))
    if len(rows) != 4*len(dates) or any(r["status"] != "MEASURED" for r in rows):
        raise ValueError("Pilot did not verify")
    protocol_file = PILOT/"baseline_float64/config/protocol.json"
    protocol = read_json(protocol_file)
    receipt = read_json(PILOT/"verified/baseline_run.json")
    if receipt["config_sha256"]["protocol.json"] != digest(protocol_file):
        raise ValueError("Pilot evaluation protocol hash mismatch")
    fit = utc(protocol["outer_fit_cutoff_utc"])
    inner = utc(protocol["inner_fit_cutoff_utc"])
    for j, product in enumerate(PRODUCTS):
        for label in train_labels(data, j, fit):
            assert data["ready"][label,j] <= fit and dates[label]+timedelta(days=5) <= fit
        for label in train_labels(data, j, inner):
            assert data["ready"][label,j] <= inner
        for h in HORIZONS:
            train = issues(data, j, h, fit_cutoff=fit)
            valid = issues(data, j, h, after=fit)
            assert all(dates[i]+timedelta(days=h) <= fit for i in train)
            assert all(dates[i] >= fit for i in valid)
            assert not set(train).intersection(valid)
    _, anchors = histories(data)
    pairs, totals = forecast_pairs(data, anchors)
    assert all(np.isfinite(data["gas"][data["source_valid"]]))
    assert set(np.flatnonzero(data["domain"])) and all(item["valid_matched_cells"] > 0 for item in totals)
    first, last = dates[0], dates[-1]+timedelta(days=5)
    for row in rows:
        if row["kind"] == "weather":
            assert utc(row["issue_utc"])-utc(row["end_exclusive_utc"]) == timedelta(days=120)
    record = dict(status="MEASURED", verified_rows=len(rows), complete_windows=len(dates),
                  first=z(first), last_exclusive=z(last), verified_forecast_pair_rows=len(pairs),
                  leading_partial=[plan["since"], z(first)], trailing_partial=[z(last), plan["until"]],
                  grid=plan["grid"], weather_latency_days=120, evaluation_fit_cutoff=z(fit),
                  inner_fit_cutoff=z(inner), pilot_plan_sha256=digest(PILOT/"plan.json"),
                  pilot_bundle_sha256=digest(PILOT/"verified/v3a_2023_unscaled.npz"), final_access=False)
    if record["pilot_bundle_sha256"] != read_json(PILOT/"verified/quality.json")["unscaled_bundle"]["sha256"]:
        raise ValueError("Pilot bundle hash mismatch")
    atomic(RUN/"pilot_integrity.json", json.dumps(record, indent=2))
    return record


def y_range(year):
    return utc(f"{year}-01-01T00:00:00Z"), utc(f"{year+1}-01-01T00:00:00Z")


def annual_stats(data, matches):
    dates = data["dates"]
    step = timedelta(days=5)
    domain = data["domain"]
    gas = data["gas"]
    start, stop = dates[0].year, dates[-1].year
    rows, counts = [], []
    for year in range(start,stop+1):
        lo, hi = y_range(year)
        exact = [i for i,date in enumerate(dates) if lo <= date and date+step <= hi]
        for j, product in enumerate(PRODUCTS):
            verified = [i for i in exact if (i,j) in data["ready"]]
            samples = gas[verified,j][:,domain].astype(np.float64)
            valid = samples[np.isfinite(samples)]
            item = dict(year=year, product=product, expected_full_windows=len(exact), verified_windows=len(verified),
                        temporal_coverage_pct=100*len(verified)/len(exact),
                        first_verified=z(dates[verified[0]]) if verified else "",
                        last_verified_end_exclusive=z(dates[verified[-1]]+step) if verified else "",
                        available_cells=valid.size, observed_domain_cells=samples.size,
                        status="MEASURED" if len(verified)==len(exact) else "INCONCLUSIVE" if verified else "NOT RUN")
            if valid.size:
                contribution = data["counts"][verified,j][:,domain][np.isfinite(samples)]
                item.update(valid_pct=100*valid.size/samples.size,
                            missing_pct=100*(samples.size-valid.size)/samples.size,
                            negative_pct=100*np.mean(valid<0), zero_pct=100*np.mean(valid==0),
                            median=float(np.median(valid)), mean=float(np.mean(valid)), std=float(np.std(valid)),
                            contributors_min=int(contribution.min()), contributors_max=int(contribution.max()))
            rows.append(item)
            for horizon in HORIZONS:
                candidates = [r for r in matches if r["product"]==product and r["horizon_days"]==horizon
                              and lo <= utc(r["issue_utc"]) and utc(r["target_end_exclusive_utc"]) <= hi]
                counts.append(dict(year=year, product=product, horizon_days=horizon, calendar_origins=len(candidates),
                                   usable_origins=sum(r["causal_history_and_target_cells"]>0 for r in candidates),
                                   matched_cells=sum(r["causal_history_and_target_cells"] for r in candidates),
                                   status=item["status"]))
    return rows, counts


def descriptive_shifts(rows):
    alerts = []
    for product in PRODUCTS:
        usable = [r for r in rows if r["product"]==product and r["status"]=="MEASURED" and r["available_cells"]]
        for a,b in zip(usable,usable[1:]):
            if a["year"]+1 != b["year"]:
                continue
            mean_sd = np.sqrt((a["std"]**2+b["std"]**2)/2)
            delta = float((b["median"]-a["median"])/mean_sd) if mean_sd else None
            coverage = b["valid_pct"]-a["valid_pct"]
            negative = b["negative_pct"]-a["negative_pct"]
            if (delta is not None and abs(delta)>=0.5) or abs(coverage)>=5 or abs(negative)>=10:
                alerts.append(dict(product=product, earlier=a["year"], later=b["year"],
                                   median_delta_pooled_std=delta, validity_delta_points=coverage,
                                   negative_delta_points=negative))
    return alerts


def processing_inventory(ledger):
    rows = Counter()
    distinct = set()
    for item in ledger:
        if item["kind"] != "s5p" or item["status"] != "MEASURED":
            continue
        for source in read_json(ROOT/item["record"])["source_records"]:
            props = source["properties"]
            year = utc(source["timestamp_utc"]).year
            orbit = (year,item["product"],props.get("ORBIT"),source["timestamp_utc"])
            if orbit in distinct:
                continue
            distinct.add(orbit)
            rows[year,item["product"],str(props.get("PROCESSOR_VERSION","")),
                 str(props.get("ALGORITHM_VERSION","")),str(props.get("HARP_VERSION",""))] += 1
    return [dict(year=y,product=p,processor_version=v,algorithm_version=a,harp_version=h,retained_orbits=n)
            for (y,p,v,a,h),n in sorted(rows.items())]


def seasonal_shift_checks(data, flags, processor_rows):
    seasons = {"DJF": (12,1,2), "MAM": (3,4,5), "JJA": (6,7,8), "SON": (9,10,11)}
    step = timedelta(days=5)
    rows = []
    for flag in flags:
        product = flag["product"]
        index = PRODUCTS.index(product)
        years = (flag["earlier"],flag["later"])
        for name, months in seasons.items():
            values = []
            for year in years:
                first,last=y_range(year)
                indices=[i for i,start in enumerate(data["dates"]) if first<=start and start+step<=last
                         and (start+step/2).month in months and (i,index) in data["ready"]]
                y=data["gas"][indices,index][:,data["domain"]]
                valid=y[np.isfinite(y)]
                values.append((len(indices),100*valid.size/y.size if y.size else None,
                               float(np.median(valid)) if valid.size else None))
            (n0,v0,m0),(n1,v1,m1)=values
            rows.append(dict(product=product,earlier=years[0],later=years[1],season=name,
                             earlier_windows=n0,later_windows=n1,earlier_valid_pct=v0,later_valid_pct=v1,
                             validity_delta_points=v1-v0 if v0 is not None and v1 is not None else None,
                             earlier_median=m0,later_median=m1,
                             median_delta=m1-m0 if m0 is not None and m1 is not None else None))
        processor = {
            y: sorted({(r["processor_version"],r["algorithm_version"]) for r in processor_rows
                       if r["year"]==y and r["product"]==product})
            for y in years
        }
        flag["processor_algorithm_pairs"] = {str(y):processor[y] for y in years}
    return rows


def quality():
    context = preflight()
    plan = context[0]
    from .v3a_lineage_recovery import AUDIT, SLOT, verify_resolution

    lineage = None
    if (AUDIT/"resolution.json").is_file():
        row = next(r for r in plan["planned"] if r["directory"]==SLOT)
        checked=verify_resolution(plan, context[1], context[3], context[4], row)
        receipt=read_json(AUDIT/"resolution.json")
        if (receipt["record_sha256"]!=digest(RUN/SLOT/"record.json") or
                receipt["source_plan_sha256"]!=digest(RUN/"plan.json") or receipt["verified"]!=checked):
            raise ValueError("The lineage recovery receipt no longer matches the verified row")
        lineage = dict(repaired_slot=SLOT, evidence_sha256=digest(AUDIT/"resolution.json"))
    data = read_archive(RUN, context=context, resolve=location, manifest_root=ROOT)
    _, anchors = histories(data)
    matches, totals = forecast_pairs(data, anchors)
    annual, annual_pairs = annual_stats(data, matches)
    statuses = Counter(r["status"] for r in data["rows"])
    complete = statuses["MEASURED"] == len(plan["planned"])
    result = dict(status="MEASURED" if complete else "INCONCLUSIVE", rows=statuses,
                  complete=complete, expected_rows=len(plan["planned"]), verified_intervals=sum(
                      all((i,j) in data["ready"] for j in range(len(PRODUCTS))) and i in data["weather"]
                      for i in range(len(data["dates"]))),
                  reused_verified=sum(r.get("reused", False) for r in data["rows"]),
                  new_verified=sum(r["status"]=="MEASURED" and not r.get("reused", False) for r in data["rows"]),
                  transport_bytes=sum((r.get("transport_bytes") or 0) for r in data["rows"] if not r.get("reused")),
                  new_row_bytes=sum(r.get("saved_bytes",0) for r in data["rows"] if not r.get("reused")),
                  grid=plan["grid"], weather_grid=plan["weather_grid"], trailing_partial=plan["trailing_partial"],
                  annual_shifts=descriptive_shifts(annual), lineage_repair=lineage,
                  final_access=False, operational_forecast=False)
    out = RUN/"verified"
    csv_write(out/"dataset_manifest.csv", data["rows"],
              [*MANIFEST_FIELDS,"reused","receipt_sha256","source_plan_sha256"])
    csv_write(out/"forecast_pairs.csv", matches, list(matches[0]))
    csv_write(out/"forecast_pair_totals.csv", totals, list(totals[0]))
    csv_write(out/"annual_quality.csv", annual, list(dict.fromkeys(k for row in annual for k in row)))
    csv_write(out/"annual_usable_origins.csv", annual_pairs, list(annual_pairs[0]))
    processor_rows = processing_inventory(data["rows"])
    if processor_rows:
        csv_write(out/"annual_processing_inventory.csv", processor_rows, list(processor_rows[0]))
    shifts = seasonal_shift_checks(data,result["annual_shifts"],processor_rows)
    if shifts:
        csv_write(out/"seasonal_shift_diagnostics.csv",shifts,list(shifts[0]))
    result["manifest_sha256"] = digest(out/"dataset_manifest.csv")
    atomic(out/"quality.json", json.dumps(result,indent=2,allow_nan=False))
    audit = RUN/"outputs"
    atomic(audit/"metrics/data_audit.json", json.dumps(result,indent=2,allow_nan=False))
    atomic(audit/"logs/data_audit.md", f"# Multiyear archive verification\n\n{result['verified_intervals']} complete intervals "
           f"and {statuses['MEASURED']} verified product rows. See the manifest for unavailable rows and source hashes.\n")
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pilot","archive"))
    args=parser.parse_args()
    print(json.dumps(audit_pilot() if args.action=="pilot" else quality(),indent=2))
