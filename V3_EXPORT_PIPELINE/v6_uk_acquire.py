"""Bounded, resumable acquisition of registered UK issue-time GEFS PMTF ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
import json
import os
from pathlib import Path
from time import perf_counter, process_time

from .contract import ROOT, digest
from .v6_surface_sources import BoundedCache, HOUR
from .v6_surface_gefs import decode_sample, eligible_assets, total_pmtf_range
from .v6_surface_pilot import write_csv, write_json


RUN = "AIRQ_ASTRA_V6_3_SURFACE_BENCHMARK_20261201"
OUT = ROOT / "experiments" / RUN
PROTOCOL = OUT / "AIRQ_ASTRA_V6_3_UK_BENCHMARK_PROTOCOL.json"
CACHE = Path(os.environ.get("LOCALAPPDATA", ROOT)) / "AirQAstra/V6-3-SouthCoast-20261201"


def config():
    if digest(PROTOCOL) != (OUT/"protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("UK development protocol changed")
    scope=json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if (scope["dates"]["all_years"]!=[2023,2024,2025] or
        scope["dates"]["calendar_days_in_each_month"]!=[3,4,5,6,7] or
        scope["dates"]["lead_hours"]!=[24,48,72] or scope["chemistry"]["sample_spacing_hours"]!=6):
        raise ValueError("UK development scope drifted")
    return scope


def schedule(scope):
    return [datetime(year,month,day,tzinfo=UTC) for year in scope["dates"]["all_years"]
            for month in range(1,13) for day in scope["dates"]["calendar_days_in_each_month"]]


def daily_gefs(nodes):
    if len(nodes)!=5:
        raise ValueError("Six-hour quadrature requires both endpoints and three interior nodes")
    return (.5*(nodes[0]+nodes[-1])+sum(nodes[1:-1]))/4


def uk_pmtf_index_range(index, cycle, lead, size):
    # Older NOAA indices capitalised Aerosol. Keep the original bytes and hash.
    normalized = index.replace(b":aerosol=Total Aerosol:", b":aerosol=Total aerosol:")
    return total_pmtf_range(normalized, cycle, lead, size)


def retry_transport(cache, retrieve):
    for attempt in range(3):
        try:
            return retrieve()
        except ValueError as exc:
            if attempt==2 or not any(reason in str(exc) for reason in (
                "Connection aborted", "RemoteDisconnected", "Read timed out", "ConnectTimeoutError",
                "HTTP 502", "HTTP 503", "HTTP 504"
            )):
                raise
            if hasattr(cache.worker,"session"):
                cache.worker.session.close()
                del cache.worker.session


def transient_get(cache, url, limit, **options):
    return retry_transport(cache,lambda:cache.get(url,limit,**options))


def run_issue(cache, scope, issue):
    saved = CACHE/"issues"/f"{issue:%Y%m%d}.json"
    if saved.is_file():
        record=json.loads(saved.read_text(encoding="utf-8"))
        if record["issue_utc"]!=issue.isoformat() or record["scope_sha256"]!=digest(PROTOCOL):
            raise ValueError("Cached issue scope differs")
        return record
    stage=dict(issue_utc=issue.isoformat(),scope_sha256=digest(PROTOCOL),status="INCOMPLETE",leads={},points={})
    try:
        cycle,required,assets,inventory=retry_transport(cache,lambda:eligible_assets(cache,scope["chemistry"],issue))
        stage.update(inventory_sha256=inventory["sha256"],inventory_url=inventory["url"],cycle_utc=cycle.isoformat(),
                     eligible_objects=len(assets))
        if len(assets)!=len(required):
            stage["detail"]="Incomplete original inventory before issue"
            return stage
        fields={}
        for lead in required:
            asset=assets[lead]
            idx,pin=transient_get(cache,asset["url"]+".idx",15_000,headers={"If-Match":asset["index_etag"]})
            if pin["response_headers"]["ETag"]!=asset["index_etag"]:
                raise ValueError("Index object differs")
            low,high=uk_pmtf_index_range(idx,cycle,lead,asset["size"])
            n=high-low+1
            if not 0<n<=scope["budgets"]["max_single_chemistry_chunk_bytes"]:
                raise ValueError("Original PMTF range exceeds per-message budget")
            body,receipt=transient_get(cache,asset["url"],n,headers={"If-Match":asset["etag"],"Range":f"bytes={low}-{high}"},
                                  expected_range=f"bytes {low}-{high}/{asset['size']}",request_class="uk_gefs_pmtf_range")
            fields[lead],unit=decode_sample(body,scope["sites"],cycle,lead)
            stage["leads"][lead]=dict(index_sha256=pin["sha256"],message_sha256=receipt["sha256"],url=asset["url"],
                object_etag=asset["etag"],index_etag=asset["index_etag"],byte_range=[low,high],bytes=n,unit=unit,
                public_object_last_modified_utc=asset["last_modified"].isoformat(),valid_utc=(cycle+lead*HOUR).isoformat())
        for site in scope["sites"]:
            sid=site["id"]
            stage["points"][sid]={h:daily_gefs([fields[i][sid] for i in range(h-18,h+7,6)]) for h in (24,48,72)}
        stage["status"]="VERIFIED_COMPLETE"
        write_json(saved,stage)
    except (ValueError,OSError,KeyError) as exc:
        stage["detail"]=str(exc)[:300]
    return stage


def acquire(phase):
    scope=config()
    all_issues=schedule(scope)
    issues=[t for t in all_issues if (phase=="full" or t.month in (1,7))]
    cache=BoundedCache(CACHE/"objects",scope["budgets"]["max_new_body_bytes"],timeout=18)
    before, start, cpu=cache.received,perf_counter(),process_time()
    if phase=="full":
        gate=json.loads((OUT/"uk_chemistry_profile.json").read_text(encoding="utf-8"))
        if not gate["pass"]:
            raise ValueError("Feasibility gate did not pass")
    records=[]
    with ThreadPoolExecutor(scope["budgets"]["max_workers"]) as pool:
        for record in pool.map(lambda t:run_issue(cache,scope,t),issues):
            records.append(record)
            if len(records)%30==0:
                print(f"{phase} {len(records)}/{len(issues)} | verified {sum(r['status']=='VERIFIED_COMPLETE' for r in records)} | logged {cache.received/1e6:.2f} MB",flush=True)
    complete=[r for r in records if r["status"]=="VERIFIED_COMPLETE"]
    projected=max((sum(lead["bytes"] for lead in r["leads"].values()) for r in complete),default=0)*len(all_issues)
    notes=dict(phase=phase,scope_sha256=digest(PROTOCOL),attempted=len(records),complete=len(complete),
        additional_body_bytes=cache.received-before,total_cached_body_bytes=cache.received,
        per_issue_max_byte_projection=projected,
        seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
        pass_=len(complete)>=.8*len(records) and 0<projected*1.05<=scope["budgets"]["max_new_body_bytes"])
    notes["pass"]=notes.pop("pass_")
    write_json(OUT/f"uk_chemistry_{phase}.json",notes)
    write_json(OUT/f"uk_{phase}_issue_receipts.json",records)
    print(json.dumps(notes),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("profile","full"))
    acquire(parser.parse_args().phase)
