"""Aggregate availability audit of independently measured CUPI-G targets."""

import csv
from datetime import UTC, datetime, timedelta
import io
import json
import math
from zipfile import ZipFile

from .v6_surface_pilot import write_json
from .v6_surface_sources import BoundedCache, HOUR, s3_listing
from .v6_uk_acquire import CACHE, OUT


def finite_hour_ends(content, allowed):
    rows=csv.reader(io.StringIO(content.decode("utf-8-sig")))
    if next(rows)[:3]!=["date","dateUTC","pm2.5"] or next(rows)[2:5]!=["mean","std","N"]:
        raise ValueError("Unexpected hourly CUPI-G schema")
    known,valid=set(),set()
    for row in rows:
        if not row or not row[1]: continue
        ist=datetime.fromisoformat(row[0].replace("/","-"))
        utc=datetime.fromisoformat(row[1].replace("/","-")).replace(tzinfo=UTC)
        if utc.minute!=30 or (ist-utc.replace(tzinfo=None))!=timedelta(hours=5,minutes=30) or utc in known:
            raise ValueError("Unexpected CUPI-G UTC phase, offset or duplicate")
        known.add(utc)
        if utc not in allowed or not row[2].strip():
            continue
        x=float(row[2])
        if math.isfinite(x) and x!=-99999 and float(row[4])>0:
            valid.add(utc)
    return valid,len(known)


def run():
    scope=json.loads((OUT/"cupig_recovery_scope.json").read_text(encoding="utf-8"))
    time_scope=json.loads((OUT/"cupig_clock_screen.json").read_text(encoding="utf-8"))
    issues=[datetime(2022,10,day,0,30,tzinfo=UTC) for day in time_scope["block_utc_origin_days"]]
    allowed={issue+h*HOUR for issue in issues for h in range(1,73)}
    cache=BoundedCache(CACHE/"india_alternative",2_000_000)
    body,receipt=cache.get(scope["source_url"],scope["maximum_bytes"],request_class="cupig_noncommercial_2022_feasibility")
    forecast_cache=BoundedCache(CACHE/"india",16_000_000)
    verified=set()
    for issue in issues:
        cycle=issue.replace(minute=0)-6*HOUR
        prefix=f"gefs.{cycle:%Y%m%d}/18/chem/pgrb2ap25/gefs.chem.t18z.a2d_0p25.f"
        listing,_=s3_listing(forecast_cache,"https://noaa-gefs-pds.s3.amazonaws.com/",prefix,90)
        cutoff=issue-timedelta(minutes=15)
        required=[prefix+f"{step:03d}.grib2"+suffix for step in range(6,85,6) for suffix in ("",".idx")]
        if all(k in listing and cycle<=listing[k]["last_modified"]<=cutoff for k in required):
            verified.add(issue)
    series=valid_hour_count=windows=matched=0
    with ZipFile(io.BytesIO(body)) as archive:
        for path in archive.namelist():
            if not path.endswith(".csv"):
                continue
            valid,_=finite_hour_ends(archive.read(path),allowed)
            series+=1
            valid_hour_count+=len(valid)
            for issue in issues:
                for lead in (24,48,72):
                    end=issue+lead*HOUR
                    if sum((end-k*HOUR in valid) for k in range(24))>=scope["required_hour_slots"]:
                        windows+=1
                        matched+=issue in verified
    result=dict(campaign_archive_sha256=receipt["sha256"],new_observation_bytes=len(body),sensor_csv_series=series,
        october_issues=len(issues),expected_distinct_site_hours=series*len(allowed),valid_site_hours=valid_hour_count,
        candidate_aligned_24h_target_windows=windows,expected_site_issue_lead_windows=series*len(issues)*3,
        eligible_prior_18utc_gefs_bracketing_inventories=len(verified),target_windows_with_candidate_forecast_inventory=matched,
        both_clock_columns_consistent=True,raw_or_row_adaptations_shared=False,
        model_scores_created=False,independent_cohort_access=False,
        warning="Low-cost optical measurements with humidity risk. Verify exact instrument site history and original forecast subsets in separate development study.")
    write_json(OUT/"india_cupig_availability.json",result)
    print(json.dumps(result))


if __name__=="__main__":
    run()
