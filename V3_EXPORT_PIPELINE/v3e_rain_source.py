"""Bounded transfer contingency for the previously declared full-window rain arm."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import requests

from . import v3d_gfs_source as d
from .contract import ROOT, digest, read_json, utc
from .v3e_source import (CONFIG, OUT, IndexedBudget, cache_path, crop, original_grid,
                         original_parity, preflight, read_cached, save, store_original)

SETTINGS = "rain_contingency_config.json"


def collect(source, config, previous, grid, budget):
    issue,cycle = map(utc,(source["issue"],source["cycle"]))
    label = f"{issue:%Y%m%d}.json"
    former = OUT/"receipts"/label
    path = OUT/"rain_receipts"/label
    original = read_json(former) if former.exists() else {}
    row = (read_json(path) if path.exists() else
           dict(issue=source["issue"],cycle=source["cycle"],fields=original.get("fields",{}),
                delivery=original.get("delivery"),attempts=original.get("attempts",[]),
                direct_primary=original.get("direct_primary",{}),rain_fields={},rain_attempts={}))
    if (row["issue"],row["cycle"])!=(source["issue"],source["cycle"]):
        raise ValueError("Rain recovery issue or initialization changed")
    if row.get("rain_status") in ("COMPLETE","DELIVERY_UNVERIFIED"):
        return row
    row["status"] = "COMPLETE" if len(row["fields"])==3 else "INCOMPLETE"
    try:
        if not row["delivery"]:
            row["delivery"] = d.source_objects(cycle,issue,dict(previous,lead_hours=config["leads_hours"]))
        assets = row["delivery"]["assets"]
        if (not all(assets.get(str(h),{}).get("verified") for h in config["leads_hours"]) or
                assets["72"]!=source["delivery"]["assets"]["72"]):
            row["status"] = row["rain_status"] = "DELIVERY_UNVERIFIED"
            return row
        for h in config["leads_hours"]:
            key = str(h)
            if key in row["fields"]:
                read_cached(cycle,h,row["fields"][key])
                row["rain_fields"][key] = row["fields"][key]
            if key in row["rain_fields"] or key in row["rain_attempts"]:
                continue
            asset = assets[key]
            try:
                lat,lon = original_grid(source)
                proof,values = original_parity(asset,cycle,h,lat,lon,None,4_000_000,budget.reserve,rain_only=True)
                crop(lat,lon,values,grid)
                local = OUT/"rain_nodd"/cache_path(cycle,h).name
                info = store_original(local,asset,lat,lon,values)
                row["rain_fields"][key] = dict(info,encoding="rain_npz")
                row["rain_attempts"][key] = dict(status="COMPLETE",**proof)
            except (requests.RequestException,OSError,ValueError) as exc:
                row["rain_attempts"][key] = dict(status="INCOMPLETE",error=f"{type(exc).__name__}: {str(exc)[:160]}")
            save(path,row)
        row["rain_status"] = "COMPLETE" if len(row["rain_fields"])==3 else "INCOMPLETE"
    except (requests.RequestException,OSError,ValueError,KeyError) as exc:
        row["rain_status"] = "INCOMPLETE"
        row["rain_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
    finally:
        save(path,row)
    return row


def main():
    start = perf_counter()
    config, previous, sources, _ = preflight()
    budget = IndexedBudget(SETTINGS,"rain_contingency_budget.json")
    grid = read_json(ROOT/"V3A_DATASET_VERSION.json")["weather_grid"]
    if read_json(OUT/"pilot.json")["status"]!="PASSED":
        raise ValueError("Source field pilot must pass before contingency")
    with ThreadPoolExecutor(budget.workers) as pool:
        rows = list(pool.map(lambda r:collect(r,config,previous,grid,budget),sources))
    save(OUT/"acquisition.json",dict(config_sha256=digest(CONFIG),plan_sha256=digest(OUT/"plan.json"),
         pilot_sha256=digest(OUT/"pilot.json"),rows=rows,seconds=perf_counter()-start,
         rain_contingency_sha256=budget.sha256,rain_reserved_bytes=budget.used))
    print(f"Rain-supported issues {sum(r.get('rain_status')=='COMPLETE' for r in rows)}/{len(rows)}",flush=True)


if __name__=="__main__":
    main()
