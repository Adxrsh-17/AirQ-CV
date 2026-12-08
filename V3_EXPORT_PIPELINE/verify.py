"""Verify the bounded export on disk and preserve explicit scientific gate state."""
import csv
from datetime import timedelta

import numpy as np

from .contract import (Grid, NO_CATALOG_ASSET, OFF_DOMAIN, UNATTRIBUTED_GAP,
                       VALID, digest, load_boundary, read_json, target_grid,
                       utc, validate_remote_records, write_json)
from .covariates import INDICES, by_availability, grid_tiles, windows
from .pilot import rows

MANIFEST_COLUMNS = (
    "dataset_version","kind","product","start_utc","end_exclusive_utc","issue_utc",
    "status","science_status","source_collection","source_band","units",
    "n_eligible_sources","n_domain_cells","n_valid_cells","coverage","exact_zeros",
    "negative_cells","upstream_gap_attribution","record_path","arrays_sha256","detail",
)


def require(condition,message):
    if not condition:
        raise ValueError(message)


def checked_sources(record,row,config,actual_grid,expected_grid):
    start,end=utc(row["start"]),utc(row["end"])
    sources=record["source_records"]
    kind=row["kind"]
    if kind=="s5p":
        policy=config["s5p"][row["product"]]
        require(actual_grid==expected_grid,"S5P export deviates from the planned grid")
        require(record["source_collection"]==policy["collection"] and record["source_band"]==policy["band"],
                "S5P product or band identity mismatch")
        fields=["column","accepted_area_fraction",*policy["diagnostics"]]
        units=dict(column=policy["units"],accepted_area_fraction="1",**policy["diagnostics"])
        candidates=record["raw_candidate_inventory"]
        evaluated=validate_remote_records(candidates,policy["collection"],start,end,
                                          limit=config["max_s5p_sources_per_product_window"],
                                          key=lambda p:p.get("ORBIT"),time_rule="whole_orbit")
        require(sources==evaluated,"Source IDs or eligible orbit assignment changed")
        require(record["upstream_gap_attribution"]=="UNAVAILABLE_IN_EE_L3","Undocumented upstream gap claim")
        return fields,units,len(sources),len(candidates)

    issue=utc(row["issue"])
    require(end<=issue and not record["publication_time_verified"],"Unverified availability claim")
    require(record["source_collection"]==config[kind]["collection"],"Covariate collection mismatch")
    if kind=="s2":
        policy=config["s2"]
        require((start,end)==windows(issue,config)[0],"Unexpected optical window")
        require(actual_grid==expected_grid,"Optical export deviates from the target grid")
        transport_tiles = record.get("transport_tiles")
        if transport_tiles is not None:
            expected_tiles = [tile.metadata() for _, _, tile in
                              grid_tiles(expected_grid, policy.get("transport_tile_cells", 24))]
            require([t["grid"] for t in transport_tiles] == expected_tiles,
                    "Optical transport tile grid mismatch")
            for item in transport_tiles:
                if item.get("outside_domain", False):
                    require(item["remote_tiff_sha256"] is None, "Unexpected out-of-domain request")
                else:
                    require(len(item["remote_tiff_sha256"]) == 64, "Optical transport tile checksum missing")
        raw_records=sources+record["excluded_by_generation_time"]
        evaluated=validate_remote_records([{"properties":r["properties"]} for r in raw_records],
                                          policy["collection"],start,end,limit=policy["max_sources"],
                                          key=lambda p:(p["system:time_start"],p["MGRS_TILE"]))
        require(raw_records==evaluated,"Optical inventory lineage mismatch")
        included,excluded=by_availability(raw_records,issue)
        require(sources==included and record["excluded_by_generation_time"]==excluded,
                "Optical generation cutoff mismatch")
        fields=[*policy["bands"],*INDICES]
        return fields,{name:"1" for name in fields},len(sources),len(raw_records)
    require((start,end)==windows(issue,config)[1],"Unexpected ERA5 day")
    require(record["weather_scenario"]=="A_LAGGED_REANALYSIS_RETROSPECTIVE","Unsupported weather scenario")
    require(actual_grid.crs=="EPSG:4326" and actual_grid.affine.a>0 and actual_grid.affine.e<0,
            "Unexpected ERA5 grid metadata")
    valid_times={start+timedelta(hours=i) for i in range(25)}
    source_dates=[utc(r["timestamp_utc"]) for r in sources]
    require(len(sources)==25 and set(source_dates)==valid_times,"Incomplete ERA5 hours")
    checked=validate_remote_records([{"properties":r["properties"]} for r in sources],
                                    config[kind]["collection"],start,end+timedelta(hours=1),
                                    limit=25,key=lambda p:p["system:time_start"])
    require(sources==checked,"ERA5 inventory lineage mismatch")
    units=dict(**config[kind]["instantaneous"],**config[kind]["accumulation"])
    return list(units),units,24,25


def check_arrays(arrays, shape, domain, fields, eligible, candidates):
    names={"values","valid","contributor_count","status"}
    require(set(arrays.files)==names,"Saved arrays do not match the V3 schema")
    data,valid,count,status = [arrays[k] for k in ("values","valid","contributor_count","status")]
    expected=(len(fields),*shape)
    require(all(a.shape==expected for a in (data,valid,count,status)),"Stored array shape drift")
    require((data.dtype,valid.dtype,count.dtype,status.dtype)==
            (np.dtype("float32"),np.dtype("bool"),np.dtype("uint16"),np.dtype("uint8")),"Stored dtype drift")
    np.testing.assert_array_equal(valid,count>0)
    np.testing.assert_array_equal(valid,np.isfinite(data))
    require(np.isnan(data[~valid]).all() and (count<=eligible).all(),"Invalid stored missing values or counts")
    gap=UNATTRIBUTED_GAP if candidates else NO_CATALOG_ASSET
    expected_status=np.where(domain[None],np.where(valid,VALID,gap),OFF_DOMAIN)
    np.testing.assert_array_equal(status,expected_status)
    require(not valid[:,~domain].any(),"Out-of-domain observations")
    return data,valid,count


def verify_product(run,row,config,expected_grid,domain):
    folder=run/row["directory"]
    receipt=read_json(folder/"record.json")
    require(all(receipt[k]==v for k,v in row.items()),"Output row differs from sealed plan")
    require(receipt["plan_sha256"]==digest(run/"plan.json"),"Result belongs to a different plan")
    array_path=folder/"arrays.npz"
    require(receipt["arrays_sha256"]==digest(array_path),"Payload checksum mismatch")
    grid=Grid(transform=tuple(receipt["grid"]["transform"]),
              **{key:val for key,val in receipt["grid"].items() if key!="transform"})
    fields,units,eligible,candidates=checked_sources(receipt,row,config,grid,expected_grid)
    # Configuration is copied verbatim and its original field order is used for array indexing.
    require(receipt["fields"]==fields and receipt["units"]==units,"Unexpected field order or units")
    if row["kind"]=="weather":
        domain=np.ones(grid.shape,bool)
    if row["kind"] == "s2" and "transport_tile_cells" in config["s2"]:
        for (i, j, _), tile in zip(grid_tiles(grid, config["s2"]["transport_tile_cells"]),
                                  receipt["transport_tiles"], strict=True):
            require(tile["outside_domain"] == (not domain[i, j].any()),
                    "Optical tile omission disagrees with the statewide domain")
    with np.load(array_path,allow_pickle=False) as arrays:
        data,valid,count=check_arrays(arrays,grid.shape,domain,fields,eligible,candidates)
    if row["kind"]=="s5p":
        minimum=config["minimum_orbit_coverage"]
        require((data[1][valid[1]]>=minimum-1e-6).all() and (data[1][valid[1]]<=1+1e-6).all(),
                "Target area fraction out of range")
        np.testing.assert_array_equal(count[0],count[1])
        require((count[2:]<=count[0]).all(),"Quality diagnostics exceed target contributor support")
    if row["kind"]=="weather":
        require((count==24).all(),"Incomplete hourly support")
    return dict(science_status=receipt["science_status"], source_collection=receipt["source_collection"],
                source_band=receipt.get("source_band",""),units=units[fields[0]],
                n_eligible_sources=eligible,n_domain_cells=int(domain.sum()),
                n_valid_cells=int(valid[0].sum()),coverage=float(valid[0].sum()/domain.sum()),
                exact_zeros=int((data[0][valid[0]]==0).sum()),negative_cells=int((data[0][valid[0]]<0).sum()),
                upstream_gap_attribution=receipt.get("upstream_gap_attribution",""),
                record_path=str((folder/"record.json").relative_to(run)),
                arrays_sha256=receipt["arrays_sha256"],replay_passed=receipt.get("replay_passed"))


def verify(run):
    plan=read_json(run/"plan.json")
    snap=run/"source_snapshot"
    for name,expected in plan["source_sha256"].items():
        require(digest(snap/name)==expected,f"Sealed recipe component changed: {name}")
    config=read_json(snap/"pilot.json")
    geom=load_boundary(snap/"tamil_nadu.geojson")
    grid,domain=target_grid(config,geom)
    require(grid.metadata()==plan["grid"] and int(domain.sum())==plan["n_domain"],"Grid drift")
    require(digest(run/"domain.npy")==plan["domain_sha256"],"Domain raster checksum changed")
    np.testing.assert_array_equal(domain,np.load(run/"domain.npy",allow_pickle=False))
    expected=list(rows(config))
    require(expected==plan["planned"],"Plan drift")
    attempt=read_json(run/"attempt.json") if (run/"attempt.json").is_file() else {"status":"PLANNED"}
    failures = {entry["directory"]: entry for entry in attempt.get("failures", [])}
    manifest=[]
    checks=[]
    for row in expected:
        item=dict(dataset_version=plan["version"],kind=row["kind"],product=row["product"],
                  start_utc=row["start"],end_exclusive_utc=row["end"],issue_utc=row["issue"])
        if not (run/row["directory"]/"record.json").exists():
            failed = failures.get(row["directory"])
            if failed:
                item.update(status="FAILED",detail=failed["error"])
            else:
                item.update(status="NOT_RUN",detail=attempt["status"])
        else:
            try:
                result=verify_product(run,row,config,grid,domain)
                checks.append(dict(product=row["product"],kind=row["kind"],**result))
                result.pop("replay_passed")
                item.update(result,status="MEASURED")
            except (ValueError,KeyError,OSError,AssertionError) as exc:
                item.update(status="FAILED",detail=str(exc).splitlines()[0][:180])
        manifest.append(item)
    with (run/"V3_DATASET_MANIFEST.csv").open("x",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(manifest)

    gas=[r for r in checks if r["kind"]=="s5p"]
    coverage={}
    for name in config["s5p"]:
        product=[r["coverage"] for r in gas if r["product"]==name]
        coverage[name]=dict(min=min(product),max=max(product)) if product else None
    spread=any(r is not None and r["max"]-r["min"]>=config["min_pilot_coverage_spread"] for r in coverage.values())
    missing=any(r["coverage"]<1 for r in gas)
    signed_so2=any(r["product"]=="SO2" and r["negative_cells"]>0 for r in gas)
    replay=sum(r["replay_passed"] is True for r in gas)
    complete=len(checks)==len(expected) and attempt["status"]=="PAYLOAD_WRITTEN"
    passed=complete and replay==3 and missing and signed_so2 and spread
    report=dict(scope="V3_L3_TRANSPORT",remote_status=attempt["status"],
                n_expected=len(expected),n_measured=len(checks),coverage_by_product=coverage,
                n_verified_replays=replay,coverage_spread_observed=spread,
                missing_in_domain_observed=missing,signed_so2_observed=signed_so2,
                l3_transport_checks="PASS" if passed else ("INCONCLUSIVE" if checks else "NOT_RUN"),
                full_scientific_gate="BLOCKED_UPSTREAM_QA_ATTRIBUTION",
                full_export_authorized=False,baseline_authorized=False,final_access=False)
    write_json(run/"validation.json",report)
    return report
