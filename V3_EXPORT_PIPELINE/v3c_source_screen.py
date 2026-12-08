"""Inventory historical optical and forecast-product availability without raster reads."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from time import perf_counter

import requests
from rasterio.warp import transform_bounds

from airq_s2_earthsearch.asset_resolver import alternate_urls
from airq_s2_earthsearch.assets import original_url, select_items
from airq_s2_earthsearch.native import NATIVE_BANDS
from airq_s2_earthsearch.pipeline import stac_search
from airq_s2_earthsearch.radiometry import read_product_xml
from .contract import ROOT, digest, read_json, utc
from .v3a_multiyear import preflight
from .v3c_predictability import CONFIG, OUT, save

SPECTRAL={"SCL":"scl","B2":"blue","B3":"green","B4":"red","B8":"nir","B11":"swir16","B12":"swir22"}


def header(url):
    try:
        response=requests.head(url,timeout=(10,15),allow_redirects=True)
        return dict(url=url,status=response.status_code,modified=response.headers.get("Last-Modified"),
                    etag=response.headers.get("ETag"),content_length=response.headers.get("Content-Length"))
    except requests.RequestException as exc:
        return dict(url=url,status=type(exc).__name__)


def old_object(receipt, issue):
    return (receipt["status"]==200 and bool(receipt.get("etag")) and bool(receipt.get("modified"))
            and parsedate_to_datetime(receipt["modified"])<=issue)


def stream_metadata(url,max_bytes=512_000):
    with requests.get(url,stream=True,timeout=(10,15)) as r:
        r.raise_for_status()
        result=bytearray()
        for block in r.iter_content(8192):
            result.extend(block)
            if len(result)>max_bytes:
                raise ValueError("Metadata payload exceeds the probe budget")
    return bytes(result)


def scene_proof(scene,issue,metadata):
    properties=scene["properties"]
    safe=properties["s2:product_uri"]
    baseline=properties["s2:processing_baseline"]
    record=dict(id=scene["id"],safe=safe,acquisition=properties["datetime"],generation=properties["s2:generation_time"],
                created=properties.get("created"),baseline=baseline,available=False,attempts={})
    aliases=scene["assets"]
    if float(baseline)<4 and all("cloud-optimized" in aliases[k].get("type","") for k in SPECTRAL.values()):
        with ThreadPoolExecutor(2) as pool:
            results=list(pool.map(header,[aliases[k]["href"] for k in SPECTRAL.values()]))
        record["attempts"]=dict(zip(SPECTRAL,results))
        record["available"]=all(old_object(r,issue) for r in results)
        return record
    tile=safe.split("_")[5][1:]
    xml=f"https://storage.googleapis.com/gcp-public-data-sentinel-2/L2/tiles/{tile[:2]}/{tile[2]}/{tile[3:]}/{safe}/MTD_MSIL2A.xml"
    metadata.mkdir(parents=True,exist_ok=True)
    try:
        original=stream_metadata(xml)
        read_product_xml(original,safe,baseline)
        file=metadata/f"{safe}.xml"
        file.write_bytes(original)
        record["xml_sha256"]=digest(file)
    except (requests.RequestException,ValueError,KeyError) as exc:
        record["failure"]=f"Exact SAFE calibration: {getattr(getattr(exc,'response',None),'status_code','') or type(exc).__name__}"
        return record
    try:
        red=original_url(aliases["red-jp2"]["href"])
        folder=red.rsplit("/",1)[0].removesuffix("/R10m")
        import json
        info=json.loads(stream_metadata(folder+"/tileInfo.json",64_000))
        bound=info["productName"].removesuffix(".SAFE")==safe.removesuffix(".SAFE") and utc(info["timestamp"])==utc(properties["datetime"])
    except (requests.RequestException,KeyError,ValueError):
        bound=False
    def target(band):
        key=SPECTRAL[band]+"-jp2"
        if key not in aliases:
            return band,[]
        asset=aliases[key]
        options=alternate_urls(dict(href=original_url(asset["href"]),stac_asset=asset),safe,band,metadata)
        checked=[]
        for url in options:
            if url.startswith("https://sentinel-s2-l2a.") and not bound:
                continue
            found=header(url)
            checked.append(found)
            if old_object(found,issue):
                break
        return band,checked
    with ThreadPoolExecutor(2) as pool:
        attempts=dict(pool.map(target,("SCL",*NATIVE_BANDS)))
    record["attempts"]=attempts
    record["available"]=all(any(old_object(result,issue) for result in r) for r in attempts.values())
    return record


def run():
    t=perf_counter()
    config=read_json(CONFIG)
    spec=config["dynamic_optical"]
    if (spec["training_year"],spec["validation_years"],spec["consecutive_issues"])!=(2021,[2022,2023],24):
        raise ValueError("Optical design differs from the pre-2024 scope")
    plan=preflight()[0]
    source=ROOT/"experiments/V3_S2_SCALING_20261124/dec_5_cold/record.json"
    g=read_json(source)["grid"]
    x,y=g["transform"][2],g["transform"][5]
    bounds=transform_bounds(g["crs"],"EPSG:4326",x,y+g["transform"][4]*g["height"],x+g["transform"][0]*g["width"],y)
    dates=[utc(row["start"]) for row in plan["planned"] if row["product"]=="NO2"]
    panels=[]
    for year in (spec["training_year"],*spec["validation_years"]):
        first=utc(f"{year}-{spec['first_issue_on_or_after_month_day']}T00:00:00Z")
        issues=[d for d in dates if d.year==year and d>=first][:spec["consecutive_issues"]]
        if len(issues)!=24 or any(b-a!=timedelta(days=5) for a,b in zip(issues,issues[1:])):
            raise ValueError("Optical panel is not consecutive")
        lag=timedelta(days=spec["lag_days"])
        width=timedelta(days=spec["lookback_days"])
        inventory=OUT/f"optical_inventory_{year}.json"
        if inventory.exists():
            candidates=read_json(inventory)["items"]
        else:
            start=perf_counter()
            items=stac_search(bounds,issues[0]-lag-width,issues[-1]-lag,max_search_items=100)
            candidates=[item for item in items if issues[0]-lag-width<=utc(item["properties"]["datetime"])<issues[-1]-lag]
            save(inventory,dict(items=candidates,seconds=perf_counter()-start,config_sha256=digest(CONFIG)))
        by_issue=[select_items(candidates,issue-lag-width,issue-lag,issue)[0] for issue in issues]
        # Availability of the first locked issue is necessary for the full consecutive panel.
        proof_file=OUT/f"optical_opening_{year}.json"
        if proof_file.exists():
            proof=read_json(proof_file)
        else:
            start=perf_counter()
            proof=[]
            for scene in by_issue[0]:
                proof.append(scene_proof(scene,issues[0],OUT/"optical_product_metadata"))
                if proof[-1]["available"]:
                    break
            save(proof_file,proof)
        found=any(row["available"] for row in proof)
        panels.append(dict(year=year,first=issues[0].isoformat(),last=issues[-1].isoformat(),issues=len(issues),
                      catalogue_items=len(candidates),generation_eligible_issues=sum(bool(s) for s in by_issue),
                      first_issue_candidate_count=len(by_issue[0]),first_issue_assets_verified=found,
                      source_probes=len(proof),catalogue_baselines=sorted({s["properties"]["s2:processing_baseline"] for s in candidates}),
                      first_issue_proof=str(proof_file.relative_to(ROOT))))
    gfs=[]
    for date in ("20210819","20220819","20230819"):
        # Previous-day 18 UTC cycle. A +24 h field is an indicative object-identity probe only.
        leaf=f"{date[:4]}/{date}/gfs.0p25.{date}18.f024.grib2"
        url=f"https://data.gdex.ucar.edu/d084001/{leaf}"
        gfs.append(dict(cycle=f"{date}18",file=header(url),inventory=header(url+".idx")))
    save(OUT/"source_screen.json",dict(status="MEASURED",optical=panels,gfs=gfs,seconds=perf_counter()-t,
         optics_gate="OPENING_ISSUES_VERIFIED" if all(row["first_issue_assets_verified"] for row in panels)
         else "FAILED_HISTORICAL_AVAILABILITY",raster_requests=0,config_sha256=digest(CONFIG)))
    print("Source metadata screen complete.",flush=True)


if __name__=="__main__":
    run()
