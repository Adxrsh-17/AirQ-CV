"""Pair the nine fixed CUPI-G issues without sharing adapted observations."""

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import UTC, datetime, timedelta
import io
import json
from math import isfinite
from pathlib import Path
from statistics import fmean
from time import perf_counter
from urllib.parse import urlencode
from zipfile import ZipFile

import numpy as np
from rasterio.io import MemoryFile

from .contract import digest, utc
from .v3d_gfs_source import NODD, object_prefix
from .v6_cupig_audit import finite_hour_ends
from .v6_observation_evidence import cache_index, payload
from .v6_recovery_sources import CACHE, GEFS, OUT, chemistry_issue, eligible, forecast_index, forecast_range, sealed
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import BoundedCache, HOUR, grib_ranges, native_cell, s3_listing
from .v6_uk_acquire import CACHE as V63_CACHE, retry_transport
from .v6_uk_benchmark import records

FIELDS = {"u": ["UGRD","10 m above ground"],"v": ["VGRD","10 m above ground"],"pblh": ["HPBL","surface"]}


class CachedCatalogues:
    def __init__(self, issues):
        self.files={r["url"]:(p,r) for p,r in cache_index(V63_CACHE/"india").values()}
        for issue in issues:
            cycle=issue.replace(minute=0)-6*HOUR
            prefix=f"gefs.{cycle:%Y%m%d}/18/chem/pgrb2ap25/gefs.chem.t18z.a2d_0p25.f"
            self.get(GEFS+"?"+urlencode({"list-type":2,"prefix":prefix,"max-keys":90}),65_000)

    def get(self,url,limit):
        file, receipt=self.files[url]
        if file.stat().st_size>limit or digest(file)!=receipt["sha256"]:
            raise ValueError("Changed predecessor forecast catalogue")
        return file.read_bytes(),receipt


def grid_anchor(site):
    lat, lon = float(site["lat"]), float(site["lon"])
    fine = bool(site["kajino_lat"]) and bool(site["kajino_lon"])
    if fine:
        a,b = float(site["kajino_lat"]),float(site["kajino_lon"])
        if max(abs(a-lat),abs(b-lon))>.0550001:
            raise ValueError(f"Coordinate sources disagree for {site['site']}")
        lat,lon = a,b
    precision = .005 if fine else .05
    cells = {native_cell(lat+i*precision,lon+j*precision)[2:] for i in (-1,1) for j in (-1,1)}
    # Also exclude a tie exactly at a nearest-centre boundary.
    tie = any(abs(((x+180)*4)%1-.5)<1e-9 for x in (lat-precision,lat+precision,lon-precision,lon+precision))
    cell = next(iter(cells)) if len(cells)==1 and not tie else None
    return dict(site, selected_metadata_lat=lat,selected_metadata_lon=lon,reported_precision_degrees=precision*2,
                stable_original_cell=cell is not None, grid_lat=cell[0] if cell else None, grid_lon=cell[1] if cell else None)


def exact_integral(values, begin, end):
    knots = sorted(values)
    if not knots[0] <= begin < end <= knots[-1]:
        raise ValueError("Full interpolation brackets are required")
    steps = np.array([begin,*[t for t in knots if begin<t<end],end])
    y = np.interp(steps,knots,[values[k] for k in knots])
    return float(np.sum(np.diff(steps)*(y[1:]+y[:-1])/2)/(end-begin))


def weather_issue(cache, issue, stations, protocol_sha):
    saved=CACHE/"cupig_wx_issues"/f"{issue:%Y%m%d}.json"
    if saved.exists():
        data=json.loads(saved.read_bytes())
        if data["protocol_sha256"]!=protocol_sha or data["issue_utc"]!=issue.isoformat():
            raise ValueError("Changed weather checkpoint scope")
        return data
    cycle=issue.replace(minute=0)-6*HOUR
    cutoff=issue-timedelta(minutes=15)
    prefix=object_prefix(cycle)
    inventory, receipt=retry_transport(cache,lambda:s3_listing(cache,NODD,prefix,180))
    result=dict(issue_utc=issue.isoformat(),cycle_utc=cycle.isoformat(),protocol_sha256=protocol_sha,
                inventory_url=receipt["url"],inventory_sha256=receipt["sha256"],leads={})
    for lead in (18,42,66):
        key=f"{prefix}{lead:03d}"
        obj,index=eligible(cycle,cutoff,inventory,key)
        idx,source=forecast_index(cache,NODD+key,index,135_000)
        parts,points={}, {s["id"]:{} for s in stations}
        for name,lo,hi in grib_ranges(idx,cycle,lead,FIELDS,obj["size"]):
            body,proof=forecast_range(cache,NODD+key,obj,lo,hi,"v64_gfs_message",5_000_000)
            with MemoryFile(body,ext=".grib2") as raw, raw.open() as field:
                tags=field.tags(1)
                unit=tags["GRIB_UNIT"].strip("[]")
                if (field.count!=1 or not np.allclose(field.res,[.25,.25]) or
                    int(tags["GRIB_REF_TIME"].split()[0])!=int(cycle.timestamp()) or
                    int(tags["GRIB_VALID_TIME"].split()[0])!=int((cycle+lead*HOUR).timestamp()) or
                    unit not in ({"m","gpm"} if name=="pblh" else {"m/s","m s-1"})):
                    raise ValueError("Unexpected issued GFS field metadata")
                for site,sample in zip(stations,field.sample([(s["lon"],s["lat"]) for s in stations]),strict=True):
                    v=float(sample[0])
                    if not isfinite(v) or (name=="pblh" and v<0):
                        raise ValueError("Missing GFS sample")
                    points[site["id"]][name]=v
            parts[name]=dict(message_sha256=proof["sha256"],unit=unit,byte_range=[lo,hi])
        result["leads"][str(lead)]=dict(points=points,url=NODD+key,etag=obj["etag"],index_etag=index["etag"],
            modified=obj["last_modified"].isoformat(),index_modified=index["last_modified"].isoformat(),
            index_sha256=source["sha256"],fields=parts)
    saved.parent.mkdir(parents=True,exist_ok=True)
    write_json(saved,result)
    return result


def pair(scope,seal):
    issues=[datetime(2022,10,d,0,30,tzinfo=UTC) for d in scope["utc_issue_days"]]
    allowed={i+h*HOUR for i in issues for h in range(1,73)}
    crosswalk=OUT/"CUPIG_STATION_CROSSWALK.csv"
    if digest(crosswalk)!=crosswalk.with_suffix(".sha256").read_text(encoding="ascii").strip():
        raise ValueError("Published grid crosswalk changed")
    locations={r["site"]:grid_anchor(r) for r in records(crosswalk)}
    body, _=payload(cache_index(V63_CACHE/"india_alternative"),scope["source_sha256"],"cupig_noncommercial_2022_feasibility")
    observations={}
    with ZipFile(io.BytesIO(body)) as archive:
        for member in archive.namelist():
            if not member.endswith(".csv"):
                continue
            site=Path(member).stem.removeprefix("CUPIG_")
            sample=archive.read(member)
            eligible_hours,_=finite_hour_ends(sample,allowed)
            times=csv.reader(io.StringIO(sample.decode("utf-8-sig")))
            next(times); next(times)
            observations[site]={t:float(row[2]) for row in times if len(row)>2 and row[1]
                and (t:=utc(row[1].replace("/","-")+"+00:00")) in eligible_hours}
    if set(observations)!=set(locations):
        raise ValueError("Campaign CSV roster does not match published site inventory")
    stations=[dict(id=site,lat=r["grid_lat"],lon=r["grid_lon"]) for site,r in locations.items() if r["stable_original_cell"]]
    write_csv(OUT/"CUPIG_GRID_AUDIT.csv",list(locations.values()))
    meta=CachedCatalogues(issues)
    chem=BoundedCache(CACHE/"cupig_gefs",scope["limits"]["chemistry_bytes"])
    wind=BoundedCache(CACHE/"cupig_gfs",scope["limits"]["weather_bytes"])
    def fetch(job):
        role,i=job
        try:
            if role=="gefs":
                return role,i,chemistry_issue(chem,meta,i,range(6,85,6),stations,seal,CACHE/"cupig_chem_issues")
            return role,i,weather_issue(wind,i,stations,seal)
        except (KeyError,ValueError,OSError) as exc:
            return role,i,dict(error=str(exc)[:260],issue_utc=i.isoformat())
    jobs=[(role,i) for i in issues for role in ("gefs","gfs")]
    with ThreadPoolExecutor(8) as pool:
        acquisitions={(r,i):result for r,i,result in pool.map(fetch,jobs)}
    # Report only masks under the campaign licence. The private analysis file stays in the local cache.
    public, private=[],[]
    for site, obs in sorted(observations.items()):
        for issue in issues:
            chemistry=acquisitions["gefs",issue]
            weather=acquisitions["gfs",issue]
            for lead in (24,48,72):
                stop=issue+lead*HOUR
                hours=[obs[stop-k*HOUR] for k in range(24) if stop-k*HOUR in obs]
                has_label=len(hours)>=18
                has_cell=locations[site]["stable_original_cell"]
                x=None; w={}
                if has_cell and "error" not in chemistry:
                    x=exact_integral({int(k):f[site] for k,f in chemistry["values"].items()},lead-17.5,lead+6.5)
                if has_cell and "error" not in weather:
                    w=weather["leads"][str(lead-6)]["points"][site]
                row=dict(site=site,issue_utc=issue.isoformat(),lead_h=lead,start_utc=(stop-24*HOUR).isoformat(),end_utc=stop.isoformat(),
                    valid_hour_count=len(hours),target_mask=int(has_label),grid_mask=int(has_cell),gefs_mask=int(x is not None),gfs_mask=int(bool(w)),
                    monitor_issue_history_mask=0, chemistry_target_pair=int(has_label and x is not None),
                    all_sources_pair=int(has_label and x is not None and bool(w)),observation_archive_sha=scope["source_sha256"],
                    gefs_inventory_sha=chemistry.get("catalogue_sha256",""),gfs_inventory_sha=weather.get("inventory_sha256",""))
                public.append(row)
                private.append(dict(row,pm25_ug_m3=fmean(hours) if has_label else None,raw_gefs_ug_m3=x,
                    u_m_s=w.get("u"),v_m_s=w.get("v"),pblh_m=w.get("pblh")))
    write_csv(OUT/"CUPIG_PAIRING_MANIFEST.csv",public)
    for role in ("gefs","gfs"):
        write_json(OUT/f"CUPIG_{role.upper()}_RECEIPTS.json",[v for (r,_),v in acquisitions.items() if r==role])
    write_csv(CACHE/"cupig_private_pairs.csv",private)
    summary=dict(protocol_sha256=seal,observations_with_18h=sum(r["target_mask"] for r in public),
        scheduled_windows=len(public),verified_issue_dates=len(issues),verified_grid_sites=len(stations),
        unique_grid_cells=len({(s["lat"],s["lon"]) for s in stations}),
        chem_cycles=sum(r=="gefs" and "error" not in v for (r,_),v in acquisitions.items()),
        weather_cycles=sum(r=="gfs" and "error" not in v for (r,_),v in acquisitions.items()),
        chemistry_target_pairs=sum(r["chemistry_target_pair"] for r in public),all_sources_pairs=sum(r["all_sources_pair"] for r in public),
        gefs_bytes=chem.received,gfs_bytes=wind.received,minimum_total_fit_and_validation_origins=60,
        models_fitted=0,baseline_gate_pass=False)
    return summary


def run():
    start=perf_counter()
    spec,seal=sealed("CUPIG_PAIRING_PROTOCOL.json")
    summary=pair(spec,seal)
    summary["wall_seconds"]=perf_counter()-start
    write_json(OUT/"CUPIG_PAIRING_EXECUTION.json",summary)
    print(json.dumps(summary))


if __name__=="__main__":
    run()
