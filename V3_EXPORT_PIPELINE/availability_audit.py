"""Metadata-only provenance audit and frozen-model dependency check."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from time import perf_counter

import numpy as np
import requests
from threadpoolctl import threadpool_limits

from .contract import PRODUCTS, ROOT, digest, read_json, utc, z
from .covariates import windows as input_windows
from .final_forecast import METHOD_ID, open_issue
from .independent_plan import (CONFIG, FINAL, FIVE, HOUR, LEADS, RUN, ee_ingest, first_issue, frozen, listed_metadata,
                               pinned, scheduled, weather_clock)
from .remote import initialize
from .v3e_source import save

OUT = ROOT/"experiments/AIRQ_ASTRA_AVAILABILITY_RESOLUTION_20261126"
AUDIT = ROOT/"AIRQ_ASTRA_SOURCE_PROVENANCE_AUDIT.json"
GCS = "https://storage.googleapis.com/storage/v1/b/gcp-public-data-arco-era5/o"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
ARCO_FIELDS = ("2m_temperature","2m_dewpoint_temperature","10m_u_component_of_wind",
               "10m_v_component_of_wind","surface_pressure","boundary_layer_height","total_precipitation")
NCAR = "https://data.gdex.ucar.edu/d633000/e5.oper.an.sfc"


def dependencies(model,bundle,references):
    issue,_=open_issue(FINAL/"synthetic_issue",bundle)
    blank=np.full_like(issue.history,np.nan)
    no_gas=replace(issue,history=blank,ages=np.full_like(issue.ages,-1),released=np.full_like(issue.released,-1))
    no_weather=replace(issue,weather=None,weather_end=None,weather_released=None)
    with threadpool_limits(limits=2):
        full,without_weather,without_gas=(model.predict(item,controls=True) for item in (issue,no_weather,no_gas))
    result=[]
    for j,product in enumerate(PRODUCTS):
        for k,h in enumerate(LEADS):
            selected=model.config["selection"][product][str(h)]
            primary=references[product][str(h)]
            eq=lambda a,b: bool(np.array_equal(a,b,equal_nan=True))
            unchanged=all(eq(full[name][j,k],without_weather[name][j,k])
                          for name in ("prediction","lower","upper","method_code"))
            controls_unchanged=eq(full["controls_b0_b1_b2"][:,j,k],without_weather["controls_b0_b1_b2"][:,j,k])
            result.append(dict(product=product,horizon_days=h,selected=selected,primary_reference=primary,
                               inference_requires_era5=selected=="B3",primary_reference_requires_era5=False,
                               selected_gas_channels=list(PRODUCTS) if selected=="B3" else [product] if selected=="B2" else [],
                               primary_reference_gas_channels=[product] if primary=="B2" else [],
                               b1_descriptive_gas_channels=[product],locked_common_mask_requires_era5=True,
                               case_eligible=False,fixture_selected_weather_invariant=unchanged,
                               fixture_controls_weather_invariant=controls_unchanged,
                               fixture_selected_gas_invariant=eq(full["prediction"][j,k],without_gas["prediction"][j,k]),
                               fixture_b3_cells=int(np.count_nonzero(full["method_code"][j,k]==METHOD_ID["B3"]))))
    return result


def response(url,params):
    start=perf_counter()
    hit=requests.get(url,params=params,timeout=(8,30))
    receipt=dict(url=hit.url,http_status=hit.status_code,server_date=hit.headers.get("Date"),
                 body_bytes=len(hit.content),seconds=round(perf_counter()-start,3))
    if hit.ok:
        return receipt,hit.json()
    return receipt,dict(request_error=hit.text[:500])


def arco_day(date):
    prefix=f"raw/date-variable-single_level/{date.replace('-','/')}/"
    glob=prefix+"{"+",".join(ARCO_FIELDS)+"}/surface*"
    receipt,blob=response(GCS,dict(prefix=prefix,matchGlob=glob,versions="true",maxResults=100,
                   fields="items(name,generation,timeCreated,updated,md5Hash,size,timeDeleted),nextPageToken"))
    return dict(http=receipt,objects=blob.get("items",[]),complete=receipt["http_status"]==200 and
                "nextPageToken" not in blob,error=blob.get("request_error"))


def object_status(member,issue):
    if not member["complete"]:
        return "QUERY_INCOMPLETE"
    versions=[o for o in member["versions"] if o.get("md5Hash") and
              utc(o["timeCreated"])<=issue and (not o.get("timeDeleted") or utc(o["timeDeleted"])>issue)]
    if len(versions)!=1:
        return "VINTAGE_UNVERIFIED"
    return "OBJECT_EXISTS_BY_ISSUE"


def arco_window(daily,row,issue):
    required=[(row["window_start"][:10],v) for v in ARCO_FIELDS]
    required.append((row["window_end"][:10],"total_precipitation"))
    details=[]
    for day,field in required:
        d=daily[day]
        objects=[o for o in d["objects"] if o["name"].endswith(f"/{field}/surface.nc")]
        item=dict(day=day,field=field,complete=d["complete"],versions=objects)
        item["status"]=object_status(item,issue)
        details.append(item)
    return dict(all_object_vintages_by_issue=all(o["status"]=="OBJECT_EXISTS_BY_ISSUE" for o in details),required=details)


def ncar_headers():
    rows=[]
    for month,last in (("202409",30),("202501",31),("202512",31)):
        url=f"{NCAR}/{month}/e5.oper.an.sfc.128_167_2t.ll025sc.{month}0100_{month}{last}23.nc"
        hit=requests.head(url,timeout=15,allow_redirects=True)
        rows.append(dict(url=hit.url,status=hit.status_code,metadata={k.lower():v for k,v in hit.headers.items()
                     if k.lower() in ("date","last-modified","etag","content-length")}))
    return rows


def sample_gas(options,ledger,gas_collections):
    samples=[]
    for p in PRODUCTS:
        index={r["properties"]["system:index"]:r["properties"] for f in (RUN/"metadata").glob(p+"_*.json")
               for r in read_json(f)}
        for issue,day in options:
            sources=ledger[p][day]["sources"]
            coll=gas_collections[p]["collection"]
            candidates=[(asset,index[asset.rsplit("/",1)[-1]],v) for asset,v in sources.items()]
            asset,props,version=min(candidates,key=lambda x:abs(x[1]["system:time_start"]%86400000-27000000))
            if not asset.startswith(coll+"/"):
                raise ValueError("S5P source outside frozen collection")
            samples.append((p,issue,day,asset,props,version))
    return samples


def gas_match(sample):
    product,issue,day,asset,props,version=sample
    name=props["PRODUCT_ID"]+".nc"
    http,body=response(CDSE,{"$filter":f"Name eq '{name}'",
                "$select":"Id,Name,ContentDate,PublicationDate,ModificationDate,Checksum,OriginDate,Online","$top":3})
    matches=[item for item in body.get("value",[]) if item.get("Name")==name]
    timely=any(item.get("PublicationDate") and utc(item["PublicationDate"])<=issue for item in matches)
    return dict(product=product,issue=z(issue),window_start=day,asset_id=asset,ee_cached_version=version,
                ee_catalogue_version_utc=z(ee_ingest(version)),ee_catalogue_version_by_issue=ee_ingest(version)<=issue,
                gee_l3_processing_utc=props.get("L3_PROCESSING_TIME"),product_id=props["PRODUCT_ID"],
                upstream_matches=matches,upstream_publication_by_issue=timely,http=http,error=body.get("request_error"))


def fetch_probes(info,cfg,ledger):
    """Small samples first. Expand metadata checks only when daily object timing warrants it."""
    OUT.mkdir(parents=True,exist_ok=True)
    cache=OUT/"remote_probe.json"
    if cache.exists():
        return read_json(cache)
    started=perf_counter()
    origins=scheduled(utc(info["first_issue"]))
    candidates=read_json(RUN/"metadata_audit.json")["checked_candidate_starts"]
    shared_sample=[origins[i] for i in (len(candidates)-1,24,48,95)]
    sample=[origins[0],*shared_sample]
    candidate_issues=scheduled(utc(candidates[0]),len(origins)+len(candidates)-1)
    daily={}
    def fetch(selection):
        days={ledger["weather"][z(i)][k][:10] for i in selection for k in ("window_start","window_end")}
        missing=sorted(days-daily.keys())
        with ThreadPoolExecutor(max_workers=8) as pool:
            daily.update(zip(missing,pool.map(arco_day,missing)))
    fetch(sample)
    sample_results={z(i):arco_window(daily,ledger["weather"][z(i)],i) for i in sample}
    # Every mature cohort shares these four dates. A failed point cannot be skipped.
    if all(sample_results[z(i)]["all_object_vintages_by_issue"] for i in shared_sample):
        fetch(candidate_issues)
    arco={z(i):arco_window(daily,ledger["weather"][z(i)],i) for i in candidate_issues
          if all(ledger["weather"][z(i)][k][:10] in daily for k in ("window_start","window_end"))}
    eligible=[x for x in candidates if all(arco.get(z(i),{}).get("all_object_vintages_by_issue")
                                         for i in scheduled(utc(x)))]
    options=[(i,z(i-3*FIVE)) for i in (origins[0],origins[48],origins[-1])]
    with ThreadPoolExecutor(max_workers=3) as pool:
        samples=list(pool.map(gas_match,sample_gas(options,ledger["gas"],cfg["s5p"])))
    result=dict(arco_daily_objects=daily,arco_windows=arco,arco_starts_with_all_timely_objects=eligible,
                arco_queries=len(daily),arco_metadata_bytes=sum(a["http"]["body_bytes"] for a in daily.values()),
                cdse_gas_samples=samples,ncar_head=ncar_headers(),elapsed_seconds=round(perf_counter()-started,2),
                raster_payload_reads=0)
    save(cache,result)
    return result


def gee_probes(base,cfg,ledger,evidence):
    history=OUT/"gee_clock_spots.json"
    future=OUT/"prospective_metadata_sample.json"
    if history.exists() and future.exists():
        return
    ee=initialize(base["project"])
    ee.data.setMaxRetries(1)

    def exact(pins):
        values=ee.List([ee.Image(asset).get("system:version") for asset in pins]).getInfo()
        return [dict(asset_id=asset,listing_version=version,system_version=actual)
                for (asset,version),actual in zip(pins.items(),values,strict=True)]

    if not history.exists():
        # The representative day with the ARCO wind-version gap.
        needed=ledger["weather"]["2025-09-01T00:00:00Z"]["sources"]
        versions={**{s["asset_id"]:s["ee_cached_version"] for s in evidence["cdse_gas_samples"]},
                  **{k:v for k,v in needed.items() if k.endswith("T00")}}
        save(history,dict(spot_count=len(versions),rows=exact(versions),payload_reads=0))
    if not future.exists():
        now=datetime.now(UTC)
        issue=first_issue(now)
        lo,hi=input_windows(issue,cfg)[1]
        collection=cfg["weather"]["collection"]
        all_versions,status=weather_clock(listed_metadata(ee,collection,lo,hi+HOUR),lo,hi,issue,collection)
        versions=pinned(all_versions)
        sample={k:versions[k] for k in list(versions)[::12]}
        save(future,dict(probed_at=z(now),issue=z(issue),start=z(lo),end=z(hi),weather=status,
                         current_asset_metadata_by_probe=sum(ee_ingest(v)<=now for v in versions.values()),
                         spot_system_versions=exact(sample) if sample else [],payload_reads=0))


def main(probe):
    model,bundle,protected,base,cfg,*_=frozen()
    scope=read_json(CONFIG)
    audit_path=RUN/"metadata_inventory.json"
    if digest(audit_path)!=scope["metadata_inventory_sha256"]:
        raise ValueError("The predecessor metadata seal changed")
    ledger=read_json(audit_path)
    evidence=fetch_probes(scope,cfg,ledger) if probe else read_json(OUT/"remote_probe.json")
    if probe:
        gee_probes(base,cfg,ledger,evidence)
    era=evidence["arco_windows"]
    gas=evidence["cdse_gas_samples"]
    matrix=dependencies(model,bundle,scope["primary_references"])
    assert [r["horizon_days"] for r in matrix if r["inference_requires_era5"]]==[5]
    current=read_json(RUN/"metadata_audit.json")
    spots=read_json(OUT/"gee_clock_spots.json")
    candidate=read_json(OUT/"prospective_metadata_sample.json")
    data=dict(status="BLOCKED_RETROSPECTIVE_PROVENANCE",ready_cases=0,forecast_cases=matrix,
              predecessor_spec_sha256=digest(CONFIG),protocol_sha256=scope["independent_protocol_sha256"],
              frozen_seals_verified=len(protected),metadata_only=True,target_payload_reads=0,
              predictor_payload_reads=0,development_2024_payload_reads=0,original_final_payload_reads=0,
              earth_engine_clocks=dict(historical_spots=spots,prospective_weather_spots=candidate["spot_system_versions"],
                                       exact_matches=sum(r.get("listing_version",r.get("listed_version"))==r["system_version"] for r in
                                                         (*spots["rows"],*candidate["spot_system_versions"]))),
              prospective=dict(status="PROPOSED_AWAITING_CUSTODIAN_AND_AUTHORIZATION",metadata_sample=candidate,
                               automated_registration_or_forecasting_run=False),
              era5=dict(current_gee_expected_hours=current["weather_present_hours"],
                        current_gee_late_possible_version_metadata=current["weather_late_hours"],
                        source_production_and_catalogue_ingestion_equivalent=False,
                        cds_september_2024_final_available_by="2024-12-05T10:54:00Z",
                        cds_timing_source="https://forum.ecmwf.int/t/final-validated-era5-product-to-differ-from-era5t-in-july-2024/6685/14",
                        era5t_correction_source="https://forum.ecmwf.int/t/era5-data-from-1st-january-2025-was-degraded-and-is-being-corrected/10689",
                        arco_predecessor_summary=read_json(RUN/"alternate_era5_metadata.json"),
                        arco_probe_windows=len(era),arco_windows_with_all_timely_objects=sum(
                            x["all_object_vintages_by_issue"] for x in era.values()),
                        arco_timing_by_window={day:dict(status=dict(Counter(r["status"] for r in entry["required"])),
                            all_object_vintages_by_issue=entry["all_object_vintages_by_issue"]) for day,entry in era.items()},
                        arco_starts_with_all_timely_objects=evidence["arco_starts_with_all_timely_objects"],
                        arco_exact_gee_grid_fields_aggregation_mask_numeric_equivalence_verified=False,
                        ncar_head=evidence["ncar_head"]),
              gas=dict(cdse_exact_matches=sum(len(r["upstream_matches"])==1 for r in gas),
                       cdse_exact_published_by_issue=sum(len(r["upstream_matches"])==1 and r["upstream_publication_by_issue"] for r in gas),
                       per_cell_seed_lineage_verified=False,gee_l3_release_inferred_from_l2_publication=False,
                       sample_receipts=gas),
              execution=dict(probe_receipt_sha256=digest(OUT/"remote_probe.json"),metadata_wall_seconds=evidence["elapsed_seconds"],
                     arco_metadata_queries=evidence["arco_queries"],arco_metadata_bytes=evidence["arco_metadata_bytes"]),
              sources=dict(era5_documentation="https://confluence.ecmwf.int/spaces/CKB/pages/76414402/ERA5+data+documentation",
                           mars="https://www.ecmwf.int/en/forecasts/access-forecasts/access-archive-datasets",
                           arco="https://github.com/google-research/arco-era5/blob/main/README.md",
                           cdse="https://documentation.dataspace.copernicus.eu/APIs/OData.html",
                           gee_version="https://developers.google.com/earth-engine/faq#how-can-i-find-the-date-an-asset-was-ingested"))
    if AUDIT.exists() and read_json(AUDIT)!=data:
        raise ValueError("Previously sealed source audit differs")
    if not AUDIT.exists():
        save(AUDIT,data)
    save(OUT/"outputs/metrics/data_audit.json",data)
    print(data["status"],"ARCO timely",data["era5"]["arco_windows_with_all_timely_objects"],"/",len(era),
          "CDSE exact",data["gas"]["cdse_exact_matches"],"/",len(gas),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-metadata",action="store_true")
    main(parser.parse_args().probe_metadata)
