"""Audit the Princeton India observation workbook and as-issued coverage without fitting."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
import io
import json
from math import isfinite
from statistics import median
from time import perf_counter
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from shapely.geometry import Point, shape

from .contract import ROOT, digest
from .v6_surface_gefs import eligible_assets
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import BoundedCache
from .v6_uk_acquire import CACHE, OUT


NS="{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
CATALOG="https://datacommons.princeton.edu/discovery/catalog/doi-10-34770-8sbc-tz25.json"


def parse_sheet(workbook, name, strings):
    with workbook.open("xl/worksheets/"+name+".xml") as handle:
        for _,node in ET.iterparse(handle,events=("end",)):
            if node.tag!=NS+"row":
                continue
            cells=[]
            for cell in node:
                val=cell.findtext(NS+"v",default="")
                cells.append((cell.get("r"), strings[int(val)] if val and cell.get("t")=="s" else val))
            yield int(node.get("r")),cells
            node.clear()


def col_id(address):
    column=0
    for character in address:
        if not "A"<=character<="Z":
            break
        column=26*column+ord(character)-ord("A")+1
    return column


def examine_workbook(body):
    geo=json.loads((ROOT/"V3_EXPORT_PIPELINE/tamil_nadu.geojson").read_text(encoding="utf-8"))
    features=geo["features"] if geo["type"]=="FeatureCollection" else [geo]
    selected=[feature for feature in features if feature.get("properties",{}).get("shapeISO")=="IN-TN"]
    if len(selected)!=1:
        raise ValueError("Expected the pinned India Tamil Nadu feature")
    boundary=shape(selected[0]["geometry"])
    with ZipFile(io.BytesIO(body)) as workbook:
        strings=["".join(item.itertext()).strip() for item in ET.fromstring(workbook.read("xl/sharedStrings.xml"))]
        sites={}
        for number,raw in parse_sheet(workbook,"sheet2",strings):
            values=[item for _,item in raw]
            if number==1:
                if values!=["Site ID","Network","Longitude","Latitude"]: raise ValueError("Changed station dictionary")
                continue
            if not values or not values[0]:
                continue
            sid,network,lon,lat=values
            lon,lat=float(lon),float(lat)
            if int(sid) in sites: raise ValueError("Duplicate workbook site")
            sites[int(sid)]=(network,lon,lat,boundary.covers(Point(lon,lat)))
        if set(sites)!=set(range(1,511)):
            raise ValueError("Changed workbook site roster")
        counts=np.zeros((4,len(sites)),dtype=int)
        hours,zero,negatives=0,0,0
        headers=[]
        for number,raw in parse_sheet(workbook,"sheet1",strings):
            if number<=2:
                headers.append(raw[0][1])
                continue
            cells=dict((col_id(address),v) for address,v in raw)
            hour=int(cells.pop(1))
            if hour!=hours+1 or hour>2952:
                raise ValueError("Hour-ID sequence differs")
            hours=hour
            month=int(np.searchsorted([744,1464,2208,2952],hour,side="left"))
            for column,value in cells.items():
                if not value or value=="NaN": continue
                number=float(value)
                if not isfinite(number): raise ValueError("Unrecognised observation missing value")
                counts[month,column-2]+=1
                zero+=number==0
                negatives+=number<0
    if hours!=2952 or headers[0]!="PM2.5 concentrations (ug/m3)" or "Hour ID" not in headers[1]:
        raise ValueError("Changed workbook target horizon or units")
    site_audit=[]
    for sid,(network,lon,lat,in_tn) in sites.items():
        month_counts=counts[:,sid-1].tolist()
        site_audit.append(dict(workbook_site=sid,network=network,lat=lat,lon=lon,within_pinned_tamil_nadu=in_tn,
            jan_finite=month_counts[0],apr_finite=month_counts[1],jul_finite=month_counts[2],oct_finite=month_counts[3],
            months_at_least_80pct=sum(n>=.8*required for n,required in zip(month_counts,[744,720,744,744])),
            row_duration_evidence="AUTHOR_QC_HOURLY",absolute_utc_and_end_clock_verified=0))
    return site_audit,dict(site_count=len(sites),hours=hours,finite_measurements=int(counts.sum()),
        missing_measurements=hours*len(sites)-int(counts.sum()),exact_zero=zero,negative=negatives,
        sites_in_tamil_nadu=sum(r["within_pinned_tamil_nadu"] for r in site_audit),
        network_counts=dict(Counter(r["network"] for r in site_audit)),
        timestamp_fields=headers,usable_utc_aligned_forecast_targets=0,
        sites_mask_80pct_by_month=[int(counts[i].__ge__(.8*n).sum()) for i,n in enumerate([744,720,744,744])],
        finite_tamil_nadu_measurements=int(counts[:,[r["workbook_site"]-1 for r in site_audit if r["within_pinned_tamil_nadu"]]].sum()))


def inventory_day(cache,issue,cycle_hours):
    records=[]
    for hour in cycle_hours:
        offset=24-hour
        fallback=dict(cycle_utc_hour=hour,archive="https://noaa-gefs-pds.s3.amazonaws.com/",
            required_start_lead_hours=offset,required_end_lead_hours=offset+72,sample_spacing_hours=6,min_delivery_margin_minutes=15)
        row=dict(issue_utc=issue.isoformat(),prior_day_cycle_utc_hour=hour,
            candidate_start_lead=offset,candidate_end_lead=offset+72,required_steps=13,
            eligible_before_issue=0,latest_eligible_obj_timestamp="",inventory_url="",inventory_sha256="",status="UNAVAILABLE",detail="")
        try:
            _,steps,assets,receipt=eligible_assets(cache,fallback,issue)
            row.update(eligible_before_issue=len(assets),
                latest_eligible_obj_timestamp=max((f["last_modified"].isoformat() for f in assets.values()),default=""),
                inventory_url=receipt["url"],inventory_sha256=receipt["sha256"],
                status="COMPLETE_PUBLIC_OBJECT_INVENTORY" if len(steps)==len(assets) else "INCOMPLETE")
        except (ValueError,OSError,KeyError) as exc:
            row["detail"]=str(exc)[:220]
        records.append(row)
        if row["status"]=="COMPLETE_PUBLIC_OBJECT_INVENTORY":
            break
    return records


def run():
    started=perf_counter()
    scope=json.loads((OUT/"india_recovery_scope.json").read_text())
    cache=BoundedCache(CACHE/"india",16_000_000)
    listing,_=cache.get(CATALOG,40_000,request_class="princeton_catalogue")
    metadata=json.loads(listing)
    if metadata["doi_value"]!="10.34770/8sbc-tz25" or not any(
        r["uri"]=="https://creativecommons.org/licenses/by/4.0/" for r in metadata["rights"]):
        raise ValueError("Unverified Princeton item or license")
    files={r["name"]:r for r in metadata["files"]}
    _,readme=cache.get(files["ReadMe.txt"]["download_url"],100_000,request_class="princeton_measurement_documentation")
    asset=files["Surface_PM25_2022.xlsx"]
    if not 0<asset["size"]<=scope["workbook_limit"]:
        raise ValueError("Princeton workbook outside the declared boundary")
    body,proof=cache.get(asset["download_url"],asset["size"],request_class="princeton_research_observations")
    if len(body)!=asset["size"]:
        raise ValueError("Princeton workbook length changed")
    site_rows,counts=examine_workbook(body)
    issues=[datetime(2022,m,d,tzinfo=UTC) for m in scope["months"] for d in scope["registered_issue_days"]]
    with ThreadPoolExecutor(6) as workers:
        batches=list(workers.map(lambda day:inventory_day(cache,day,scope["original_noaa_eligible_cycle_hours"]),issues))
    inventory=[line for batch in batches for line in batch]
    complete={r["issue_utc"] for r in inventory if r["status"]=="COMPLETE_PUBLIC_OBJECT_INVENTORY"}
    write_csv(OUT/"india_princeton_station_manifest.csv",site_rows)
    write_csv(OUT/"india_2022_gefs_issue_inventory.csv",inventory)
    write_json(OUT/"india_princeton_recovery.json",dict(counts,doi=metadata["doi_value"],rights=metadata["rights"],
        contextual_quality="Author QC filters described in published paper. Ordinal hours do not certify timezone, bounds or original issue-time availability.",
        readme_sha256=readme["sha256"],workbook_sha256=proof["sha256"],workbook_bytes=len(body),
        workbook_url=asset["download_url"],forecast_inventory_issues_probed=len(issues),
        forecast_complete_prior_day_original_inventory_issues=len(complete),
        forecast_complete_issues_by_month=dict(Counter(s[:7] for s in sorted(complete))),
        normal_access_catalogue=CATALOG,
        distinct_forecast_assets_fetched=0,trained_or_scored=False,resource_bytes_logged=cache.received,wall_seconds=perf_counter()-started))
    print(json.dumps({"archive":counts,"complete_issue_inventories":len(complete)}))


if __name__=="__main__":
    run()
