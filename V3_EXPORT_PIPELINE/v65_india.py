"""Clock corroboration and a bounded Tamil Nadu retrospective observation panel."""

from calendar import monthrange
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
import csv
import io
import json
import math
from statistics import fmean
from time import perf_counter
from urllib.parse import urlencode
from zipfile import ZipFile

from .contract import ROOT, digest
from .v6_observation_evidence import cache_index
from .v6_recovery_princeton import reference_label
from .v6_recovery_sources import CACHE as PRIOR_CACHE, OUT as PRIOR_OUT
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import BoundedCache, HOUR
from .v6_uk_acquire import transient_get
from .v65_common import CACHE, OUT, scope


def rows(blob):
    return list(csv.DictReader(io.StringIO(blob.decode("utf-8-sig"))))


def keyless_metadata(cache, endpoint, options, token, limit):
    url = "https://airquality.xkdr.org/v1/"+endpoint+("?"+urlencode(options) if options else "")
    # Public demo only. Remove authentication from the saved review evidence.
    return transient_get(cache, url, limit, headers={"Authorization":f"Bearer {token}"}, request_class="xkdr_public_demo")


def corroborate(series, reference, month, spec):
    origin = datetime(2022, month, 1, tzinfo=UTC)
    trials = []
    for step in range(spec["minimum_offset_half_hours"], spec["maximum_offset_half_hours"]+1):
        pairs = [(x, reference[t]) for index,x in series.items() if (t:=origin+(index+step/2)*HOUR) in reference]
        n = len(pairs)
        agreement = sum(abs(x-y)<=.11 for x,y in pairs)/n if n else None
        trials.append(dict(offset_hours=step/2, pairs=n, agreement=agreement))
    supported = sorted((t for t in trials if t["pairs"]>=spec["min_pairs"]), key=lambda t:t["agreement"], reverse=True)
    if len(supported)<2:
        return trials,dict(passed=False,pairs=0)
    best=supported[0]
    gap=best["agreement"]-supported[1]["agreement"]
    return trials,dict(best,gap=gap,boundary=best in (trials[0],trials[-1]),
                       passed=best["agreement"]>=spec["minimum_agreement"] and gap>=spec["minimum_gap"])


def clock_audit():
    settings=scope()["clock"]
    bundle=ROOT/"AIRQ_ASTRA_V6_INDEPENDENT_REVIEW.zip"
    if digest(bundle)!="6a001fb925883245f59c65f5c320c845df7b160acf5833a508bab93b58ac84b7":
        raise ValueError("Independent review ZIP has changed")
    with ZipFile(bundle) as z:
        extract=rows(z.read(next(n for n in z.namelist() if n.endswith("PRINCETON_CC_BY_ANCHOR_CELLS.csv"))))
    source=defaultdict(dict)
    for r in extract:
        if r["pm25_ug_m3"] and math.isfinite(float(r["pm25_ug_m3"])):
            source[int(r["workbook_site"]),int(r["campaign_month"])][int(r["zero_based_nominal_month_hour"])]=float(r["pm25_ug_m3"])
    prior=rows((PRIOR_OUT/"PRINCETON_REFERENCE_COMPARISONS.csv").read_bytes())
    proofs=cache_index(PRIOR_CACHE/"princeton_reference")
    trends, best = [], []
    for r in prior:
        site,month=int(r["workbook_site"]),int(r["month"])
        sha=r["reference_sha256"]
        path,_=proofs[sha]
        if digest(path)!=sha:
            raise ValueError("Station reference cache changed")
        cpcb=site==215
        shift=0 if r["role"]=="as_published" else (60 if cpcb else 30)
        reference={reference_label(x["collected_at"],cpcb)+timedelta(minutes=shift):float(x["value"])
                   for x in rows(path.read_bytes()) if datetime.fromisoformat(x["collected_at"]).day in (5,6,7)}
        t,b=corroborate(source[site,month],reference,month,settings)
        ident=dict(site=site,month=month,role=r["role"],reference_sha256=sha,geography_pass=r["geography_pass"]=="True")
        trends.extend(dict(ident,**q) for q in t)
        best.append(dict(ident,**b,qualifies=ident["geography_pass"] and b["passed"]))
    write_csv(OUT/"PRINCETON_EXPANDED_SEARCH.csv",trends)
    write_csv(OUT/"PRINCETON_CORRECTED_COMPARISONS.csv",best)
    corrections={"original_chennai_candidate_pairs":sum(int(r["pairs"]) for r in prior if r["workbook_site"]=="504" and r["role"]=="candidate_period_end" and r["clock_check_pass"]=="True"),
        "original_chennai_qualifying_months":sum(r["workbook_site"]=="504" and r["role"]=="candidate_period_end" and r["clock_check_pass"]=="True" for r in prior),
        "original_workbook_gate_preserved":True,"admitted_princeton_windows":0,
        "expanded_expected_network_mapping":"XKDR labels and candidate interval ends treated as separate hypotheses. One CPCB anchor and two geographically consistent AirNow anchors share dependent copies, with unverified station history."
    }
    write_json(OUT/"INDEPENDENT_AUDIT_CORRECTIONS.json",corrections)


def qc_station_month(items, station):
    times=defaultdict(set)
    counts=Counter(n_raw=0)
    for row in items:
        counts["n_raw"]+=1
        if row["station_id"]!=station or row["parameter_name"]!="PM2.5" or row["unit"].replace("μ","µ") not in {"µg/m³","µg/m3","ug/m3"}:
            raise ValueError("Unexpected monitoring identity or unit")
        label=datetime.fromisoformat(row["collected_at"])
        if label.minute or label.second or label.microsecond:
            counts["subhour"]+=1
        t=reference_label(row["collected_at"],True)+HOUR
        try:
            value=float(row["value"])
        except (ValueError, TypeError):
            value=math.nan
        if not math.isfinite(value):
            counts["missing_value"]+=1
            times[t].add(None)
            continue
        if value<0:
            counts["negative"]+=1
        if value>1000:
            counts["extreme_review"]+=1
        if value in times[t]:
            counts["identical_duplicate"]+=1
        times[t].add(value)
    valid={}
    for stamp,values in times.items():
        if len(values)!=1:
            counts["conflicting_time"]+=1
            continue
        value=next(iter(values))
        if value is not None and value>=0:
            valid[stamp]=value
    repeats=set()
    run=[]
    for stamp,value in sorted(valid.items()):
        if run and (stamp-run[-1]!=HOUR or value!=valid[run[-1]]):
            if len(run)>=12: repeats.update(run)
            run=[]
        run.append(stamp)
    if len(run)>=12: repeats.update(run)
    counts["fixed_run_sensitivity"]=len(repeats)
    if counts["subhour"]:
        return {},set(),counts
    return valid,repeats,counts


def contained_ends(issue, lead):
    stop=issue+lead*HOUR
    start=stop-24*HOUR
    # CPCB hourly labels are offset half an hour in UTC. Keep only contained hours.
    return [start+(n+.5)*HOUR for n in range(1,24)]


def tamil_nadu():
    start=perf_counter()
    spec=scope()["tn"]
    cache=BoundedCache(CACHE/"xkdr",spec["byte_budget"],timeout=12)
    index=cache_index(PRIOR_CACHE/"princeton_reference")
    # Reuse the provider's published public-demo request from the private receipt.
    registry,receipt=next((p,r) for p,r in index.values() if r["request_class"]=="princeton_xkdr_tn_metadata")
    if digest(registry)!=receipt["sha256"]:
        raise ValueError("Station registry seal changed")
    token=receipt["request_headers"]["Authorization"].split(" ",1)[1]
    stations={r["station_id"]:r for r in rows(registry.read_bytes()) if r["station_id"] in spec["stations"]}
    if set(stations)!=set(spec["stations"]) or any(r["source"]!="cpcb_caaqm" for r in stations.values()):
        raise ValueError("Station roster differs")
    write_csv(OUT/"TN_STATION_IDENTITIES.csv",list(stations.values()))
    metadata,meta_receipt=keyless_metadata(cache,"meta",{},token,100_000)
    meta=json.loads(metadata)
    write_json(OUT/"XKDR_API_METADATA.json",dict(meta,sha256=meta_receipt["sha256"]))
    def acquire(job):
        station,year,month=job
        ref=dict(station=station,year=year,month=month,source_sha256="",error="")
        try:
            arguments=dict(station=station,parameter="PM2.5",start=f"{year}-{month:02d}-01",end=f"{year}-{month:02d}-{monthrange(year,month)[1]:02d}",format="csv")
            body,receipt=keyless_metadata(cache,"measurements",arguments,token,110_000)
            raw=rows(body)
            limit=meta["max_rows_per_query"]
            if len(raw)>=limit:
                raise ValueError("Truncated provider response")
            valid,repeats,counts=qc_station_month(raw,station)
            ref.update(source_sha256=receipt["sha256"],source_url=receipt["url"],**counts)
            ref["valid_hourly"]=len(valid)
        except (ValueError,OSError,KeyError) as exc:
            ref.update(error=str(exc)[:260],valid_hourly=0)
            valid,repeats={},set()
        return ref,valid,repeats
    jobs=[(s,y,m) for s in spec["stations"] for y in spec["years"] for m in spec["months"]]
    with ThreadPoolExecutor(6) as pool:
        acquired=list(pool.map(acquire,jobs))
    audit, manifest, private=[],[],[]
    for (station,year,month),(receipt,good,repeats) in zip(jobs,acquired,strict=True):
        audit.append(receipt)
        for day in range(3,26):
            issue=datetime(year,month,day,tzinfo=UTC)
            for lead in (24,48,72):
                ends=contained_ends(issue,lead)
                use=[good[x] for x in ends if x in good]
                sens=[good[x] for x in ends if x in good and x not in repeats]
                row=dict(station=station,issue_utc=issue.isoformat(),year=year,month=month,lead_h=lead,
                    available_hour_count=len(use),maximum_contained_hours=len(ends),target_mask=int(len(use)>=18),
                    sensitivity_hours=len(sens),sensitivity_mask=int(len(sens)>=18),
                    source_sha256=receipt["source_sha256"],operational_history_mask=0)
                manifest.append(row)
                private.append(dict(row,pm25_research_ug_m3=fmean(use) if len(use)>=18 else None))
    # Standardize columns before CSV serialization when a source call failed.
    fields=sorted(set().union(*(r for r in audit)))
    write_csv(OUT/"TN_SOURCE_QC.csv",[{k:r.get(k) for k in fields} for r in audit])
    write_csv(OUT/"TN_DEVELOPMENT_MASKS.csv",manifest)
    write_csv(CACHE/"tn_private_targets.csv",private)
    support=[]
    for year in spec["years"]:
        subset=[r for r in manifest if r["year"]==year]
        matched=[r for r in subset if r["target_mask"]]
        support.append(dict(year=year,planned=len(subset),eligible=len(matched),
            origins=len({r["issue_utc"] for r in matched}),months=len({r["month"] for r in matched}),
            sensitivity=sum(r["sensitivity_mask"] for r in subset)))
    result=dict(source="XKDR v1 CPCB retrospective research measurements",support=support,
        quantitative_gate_pass=all(x["eligible"]/x["planned"]>=.7 and x["origins"]>=72 and x["months"]==4 for x in support),
        qc_files=len(audit),invalid_or_unavailable_files=sum(bool(x["error"] or x.get("subhour")) for x in audit),
        counts=dict(sum((Counter({k:x.get(k,0) for k in ("n_raw","valid_hourly","subhour","negative","identical_duplicate","conflicting_time","fixed_run_sensitivity","extreme_review")}) for x in audit),Counter())),
        logged_bytes=cache.received,wall_seconds=perf_counter()-start)
    write_json(OUT/"TN_EXECUTION.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    clock_audit()
    tamil_nadu()
