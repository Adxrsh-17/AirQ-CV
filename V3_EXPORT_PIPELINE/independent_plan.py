"""Metadata-only audit for the preregistered independent confirmation."""

import argparse
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
import json
from time import perf_counter
import warnings

from .contract import HERE, ROOT, PRODUCTS, digest, ee_time, read_json, utc, validate_remote_records, z
from .covariates import windows as predictor_windows
from .final_forecast import EPOCH, OUT as FINAL, WX_FIELDS, open_bundle
from .remote import S5P_PROPERTIES, initialize
from .v3a_multiyear import preflight
from .v3a_residual import verify_seals
from .v3e_source import save

RUN = ROOT/"experiments/AIRQ_ASTRA_INDEPENDENT_PREPARATION_20261126"
CONFIG = ROOT/"AIRQ_ASTRA_INDEPENDENT_RUN_CONFIG.json"
FIVE = timedelta(days=5)
HOUR = timedelta(hours=1)
LEADS = (5,10,15,30,60,120)
N_ISSUES = 96
HISTORICAL_END = utc("2025-01-01T00:00:00Z")
AUDIT_AS_OF = utc("2026-11-26T00:00:00Z")
INDEPENDENT_DOC = ROOT/"AIRQ_ASTRA_INDEPENDENT_EVALUATION_PROTOCOL.md"


def first_issue(boundary):
    quotient, remainder = divmod(boundary-EPOCH,FIVE)
    return EPOCH+(quotient+bool(remainder))*FIVE


def scheduled(first,count=N_ISSUES):
    return [first+i*FIVE for i in range(count)]


def target_window(issue,lead):
    return issue+timedelta(days=lead-5),issue+timedelta(days=lead)


def schedule(start):
    issues=scheduled(start)
    targets=sorted({target_window(issue,lead) for issue in issues for lead in LEADS})
    history=[issue-timedelta(days=15) for issue in issues]
    return issues,targets,history


def maturity_candidates():
    start=first_issue(HISTORICAL_END)
    latest=AUDIT_AS_OF-timedelta(days=595)
    return scheduled(start,1+(latest-start)//FIVE)


def ee_ingest(value):
    if not isinstance(value,int) or value<10**15:
        raise ValueError("Missing or malformed Earth Engine ingestion vintage")
    return datetime(1970,1,1,tzinfo=UTC)+timedelta(microseconds=value)


def pinned(records):
    return {r["asset_id"]:r["properties"]["system:version"] for r in records}


def weather_clock(raw,start,end,issue,collection):
    exact={start+h*HOUR for h in range(25)}
    records=validate_remote_records(raw,collection,start,end+HOUR,limit=25,
                                    key=lambda p:p["system:time_start"])
    valid_times={utc(r["timestamp_utc"]) for r in records}
    late=unknown=0
    for row in records:
        try:
            ingested=ee_ingest(row["properties"].get("system:version"))
            if ingested<utc(row["timestamp_utc"]):
                raise ValueError("Reanalysis metadata predates its valid timestamp")
            late+=ingested>issue
        except ValueError:
            unknown+=1
    return records, dict(hours_present=len(valid_times&exact),complete=valid_times==exact,
                         after_issue_hours=late,unknown_release_hours=unknown,
                         eligible=valid_times==exact and late==unknown==0)


def frozen():
    final=FINAL/"bundle"
    registry=read_json(ROOT/"V3A_EXPERIMENT_REGISTRY.json")["final_system"]
    model,manifest=open_bundle(final)
    protected={ROOT/p:h for p,h in read_json(FINAL/"input_seal.json")["inputs"].items()}
    protected.update({INDEPENDENT_DOC:registry["independent_protocol_sha256"],
        ROOT/"AIRQ_ASTRA_FINAL_CONFIG.json":registry["config_sha256"],
        ROOT/"AIRQ_ASTRA_CONSOLIDATED_RESULTS.csv":registry["results_sha256"],
        FINAL/"profile.json":registry["profile_sha256"],
        final/"bundle.json":registry["bundle_sha256"],final/"model.npz":manifest["arrays_sha256"]})
    for name,checksum in registry["implementation_sha256"].items():
        protected[HERE/name]=checksum
    verify_seals(protected)
    base,cfg,boundary,grid,domain=preflight()
    if (registry["final_access"] or model.config["final_access"] or base["grid"]!=manifest["grid"] or
            base["weather_grid"]!=manifest["weather_grid"]):
        raise ValueError("Historical archive locks or frozen grid differ")
    return model,manifest,protected,base,cfg,boundary,grid,domain


def cache(path,compute):
    if path.exists():
        return read_json(path)
    payload=compute()
    save(path,payload)
    return payload


def chunks(values,n):
    return [values[i:i+n] for i in range(0,len(values),n)]


def listed_metadata(ee,collection,start,end,geometry=None):
    """REST asset metadata with sparse fields. The provider update time bounds the current view."""
    condition=f'startTime >= "{z(start)}" AND startTime < "{z(end)}"'
    if geometry:
        condition+=f" AND intersects({json.dumps(json.dumps(geometry,separators=(',',':')))})"
    params={"parent":collection,"filter":condition,"view":"FULL","pageSize":1000,
            "fields":"nextPageToken,assets(id,startTime,endTime,updateTime,properties)"}
    rows=[]
    for _ in range(6):
        page=ee.data.listAssets(dict(params))
        for asset in page["assets"]:
            props={k:v for k,v in asset.get("properties",{}).items() if k in S5P_PROPERTIES}
            props["system:index"]=asset["id"].rsplit("/",1)[-1]
            props["system:time_start"]=int(utc(asset["startTime"]).timestamp()*1000)
            if asset.get("endTime"):
                props["system:time_end"]=int(utc(asset["endTime"]).timestamp()*1000)
            if asset.get("updateTime"):
                delta=utc(asset["updateTime"])-datetime(1970,1,1,tzinfo=UTC)
                props["system:version"]=((delta.days*86400+delta.seconds)*1_000_000+delta.microseconds)
            rows.append({"properties":props})
        if not page.get("nextPageToken"):
            return rows
        params["pageToken"]=page["nextPageToken"]
    raise ValueError("Catalogue exceeded the bounded metadata page limit")


def weather_raw(ee,collection,issues,cfg):
    clocks=[predictor_windows(issue,cfg)[1] for issue in issues]
    raw=listed_metadata(ee,collection,clocks[0][0],clocks[-1][1]+HOUR)
    required={start+h*HOUR for start,_ in clocks for h in range(25)}
    return [r for r in raw if ee_time(r["properties"]["system:time_start"]) in required]


def s5p_check(blob,dates,product,cfg):
    lookup=defaultdict(list)
    epoch=dates[0]
    for row in blob:
        instant=ee_time(row["properties"]["system:time_start"])
        index=(instant-epoch)//FIVE
        if 0<=index<len(dates):
            lookup[dates[index]].append(row)
    result={}
    policy=cfg["s5p"][product]
    for day in dates:
        raw=lookup[day]
        try:
            records=validate_remote_records(raw,policy["collection"],day,day+FIVE,
                limit=cfg["max_s5p_sources_per_product_window"],key=lambda p:p.get("ORBIT"),time_rule="whole_orbit")
            processors=Counter(r["properties"].get("PROCESSOR_VERSION") or "UNREPORTED" for r in records)
            algorithm=Counter(r["properties"].get("ALGORITHM_VERSION") or "UNREPORTED" for r in records)
            latest=None
            unknown=0
            for record in records:
                try:
                    ps=record["properties"]
                    if ps.get("L3_PROCESSING_TIME") is None:
                        raise ValueError("No recorded L3 processing")
                    delivered=ee_ingest(ps.get("system:version"))
                    processing=ee_time(ps["L3_PROCESSING_TIME"])
                    if delivered<processing or processing<utc(record["sensing_end_utc"]):
                        raise ValueError("Impossible processing chronology")
                    latest=max(delivered,latest) if latest else delivered
                except (TypeError,ValueError):
                    unknown+=1
            ready=max(latest,day+3*FIVE) if records and not unknown else None
            result[z(day)]=dict(valid_metadata=bool(records),eligible_orbits=len(records),candidates=len(raw),
                                unknown_release_records=unknown,ready_at_utc=z(ready) if ready else None,
                                processor_versions=dict(processors),algorithm_versions=dict(algorithm),sources=pinned(records))
        except (KeyError,TypeError,ValueError) as exc:
            result[z(day)]=dict(valid_metadata=False,eligible_orbits=0,candidates=len(raw),reason=str(exc))
    return result


def sample_image_headers(ee,cfg,gas,weather):
    samples={}
    rows=[(product,cfg["s5p"][product]["collection"],
           next((r["sources"] for r in gas[product].values() if r["valid_metadata"]),{}),
           [cfg["s5p"][product]["band"],*cfg["s5p"][product]["diagnostics"]]) for product in PRODUCTS]
    rows.append(("ERA5",cfg["weather"]["collection"],next((r["sources"] for r in weather.values() if r["hours_present"]==25),{}),list(WX_FIELDS)))
    for role,collection,versions,fields in rows:
        if not versions:
            samples[role]={"status":"NO_METADATA_SAMPLE"}
            continue
        identity,version=next(iter(versions.items()))
        asset=ee.data.getAsset(identity)
        bands={b["id"]:b for b in asset.get("bands",[])}
        names=list(bands)
        compatible=set(fields)<=set(names)
        samples[role]=dict(asset_id=identity,asset_version=version,provider_update_time=asset.get("updateTime"),
                           bands_present=compatible,required_bands=fields,
                           band_header=bands.get(fields[0],{}))
    return samples


def audit():
    if CONFIG.is_file():
        specification=read_json(CONFIG)
        if (digest(RUN/"metadata_audit.json")!=specification["metadata_audit_sha256"] or
                digest(RUN/"metadata_inventory.json")!=specification["metadata_inventory_sha256"]):
            raise ValueError("The sealed metadata audit differs from the frozen specification")
        print("Sealed metadata audit retained. New provenance requires a separate run.")
        return
    start=perf_counter()
    _,manifest,protected,base,cfg,boundary,grid,domain=frozen()
    candidates=maturity_candidates()
    first=candidates[0]
    issued=scheduled(first,N_ISSUES+len(candidates)-1)
    main_issues,targets,hist=schedule(first)
    limits={"gas_start":z(hist[0]),"gas_end_exclusive":z(targets[-1][1]),"weather_issues":len(issued)}
    with warnings.catch_warnings(record=True) as alerts:
        warnings.simplefilter("always")
        ee=initialize(base["project"])
        ee.data.setMaxRetries(1)
        # Only metadata requests are made below.
    weather={}
    weather_col=cfg["weather"]["collection"]
    for group in chunks(issued,16):
        cache_file=RUN/"metadata"/f"era5_{group[0]:%Y%m%d}_{group[-1]:%Y%m%d}.json"
        raw=cache(cache_file,lambda:weather_raw(ee,weather_col,group,cfg))
        bucket=defaultdict(list)
        for row in raw:
            bucket[ee_time(row["properties"]["system:time_start"]).date()].append(row)
        for issue in group:
            a,b=predictor_windows(issue,cfg)[1]
            daily=[r for r in (*bucket[a.date()],*bucket[b.date()]) if a<=ee_time(r["properties"]["system:time_start"])<=b]
            records,published=weather_clock(daily,a,b,issue,weather_col)
            weather[z(issue)]=dict(**published,window_start=z(a),window_end=z(b),sources=pinned(records))
    passing_weather=[z(begin) for begin in candidates if all(weather[z(i)]["eligible"] for i in scheduled(begin))]
    # If any period clears the weather gate, inspect its targets too. Otherwise audit only the earliest proposed period.
    inspection_start=min([first,*[utc(x) for x in passing_weather]])
    inspection_end=max([targets[-1][1],*[schedule(utc(x))[1][-1][1] for x in passing_weather]])
    days=scheduled(inspection_start-timedelta(days=15),int((inspection_end-(inspection_start-timedelta(days=15)))//FIVE))
    from pyproj import Transformer
    lo,bottom,hi,top=Transformer.from_crs(grid.crs,"EPSG:4326",always_xy=True).transform_bounds(*grid.bounds)
    geometry={"type":"Polygon","coordinates":[[[lo,bottom],[hi,bottom],[hi,top],[lo,top],[lo,bottom]]]}
    def gas_source(product):
        collection=cfg["s5p"][product]["collection"]
        records=[]
        for group in chunks(days,14):
            key=RUN/"metadata"/f"{product}_{group[0]:%Y%m%d}_{group[-1]:%Y%m%d}.json"
            records.extend(cache(key,lambda:listed_metadata(ee,collection,group[0],group[-1]+FIVE,geometry)))
        return product,s5p_check(records,days,product,cfg)
    gas=dict(gas_source(product) for product in PRODUCTS)
    headers=cache(RUN/"metadata/header_samples.json",lambda:sample_image_headers(ee,cfg,gas,weather))
    failed=[]
    for text in passing_weather:
        candidate=utc(text)
        if all(gas[p].get(z(lo),{}).get("valid_metadata") for lo,_ in schedule(candidate)[1] for p in PRODUCTS):
            failed.append(text)   # Target metadata only. Actual spatial support remains sealed.
    selected=utc(failed[0]) if failed else first
    issues,targets,history=schedule(selected)
    source_days={}
    for p,ledger in gas.items():
        rows=[ledger[z(a)] for a,b in targets]
        source_days[p]=dict(target_windows=len(rows),inventory_usable=sum(i["valid_metadata"] for i in rows),
            candidates=sum(i["candidates"] for i in rows),
            eligible_orbits=sum(i["eligible_orbits"] for i in rows),
            processor_versions=dict(sum((Counter(i.get("processor_versions",{})) for i in rows),Counter())),
            algorithm_versions=dict(sum((Counter(i.get("algorithm_versions",{})) for i in rows),Counter())),
            latest_gas_nominal_windows=sum(bool(ledger[z(a)].get("ready_at_utc")) for a in history),
            nominal_latest_available_by_issue=sum(bool(ledger[z(a)].get("ready_at_utc")) and
                utc(ledger[z(a)]["ready_at_utc"])<=i for i,a in zip(issues,history,strict=True)))
    weather_rows=[weather[z(i)] for i in issues]
    status=("METADATA_CANDIDATE_ONLY" if failed else "BLOCKED_TARGET_METADATA" if passing_weather else
            "BLOCKED_HISTORICAL_ERA5_VINTAGE")
    verification=dict(status=status,
        audited_utc=z(AUDIT_AS_OF),candidate_start=z(selected),first_issue=z(issues[0]),last_issue=z(issues[-1]),
        target_end_exclusive=z(targets[-1][1]),checked_candidate_starts=[z(i) for i in candidates],
        weather_gate_starts=passing_weather,metadata_gate_starts=failed,
        weather_complete_windows=sum(r["complete"] for r in weather_rows),
        weather_delivered_windows=sum(r["eligible"] for r in weather_rows),
        weather_present_hours=sum(r["hours_present"] for r in weather_rows),
        weather_late_hours=sum(r["after_issue_hours"] for r in weather_rows),
        weather_unknown_hours=sum(r["unknown_release_hours"] for r in weather_rows),
        gas_summary=source_days,header_samples=headers,scope=limits,
        restricted_mode=any("restricted mode" in str(w.message).lower() for w in alerts),
        seconds=perf_counter()-start,predecessor_seals=len(protected),target_payload_reads=0,
        predictor_payload_reads=0,local_development_2024_payload_reads=0)
    save(RUN/"metadata_inventory.json",dict(gas=gas,weather=weather))
    save(RUN/"metadata_audit.json",verification)
    verify_seals(protected)
    print(verification["status"],len(candidates),len(passing_weather),verification["weather_complete_windows"],
          verification["weather_delivered_windows"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    audit()
