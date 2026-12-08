"""Verify V6.4 measurements and predecessor seals without acquisition or fitting."""

from collections import Counter
from datetime import timedelta
import json
import math
from statistics import fmean
from time import perf_counter
from xml.etree import ElementTree as ET

from .contract import ROOT, digest, utc
from .v6_observation_evidence import cache_index
from .v6_recovery_sources import CACHE, OUT, GEFS, eligible, sealed
from .v6_surface_pilot import write_json
from .v6_surface_sources import HOUR
from .v6_uk_acquire import OUT as OLD_OUT, CACHE as OLD_CACHE
from .v6_uk_benchmark import records
from .v6_uk_verify import ancestors


def read(name):
    return json.loads((OUT/name).read_bytes())


def source_hash(index, checksum, url):
    file, receipt=index[checksum]
    if receipt["url"]!=url or digest(file)!=checksum:
        raise ValueError("An acquired object differs from its receipt")
    return file


def verify_delivery(rows, original, raw, weather=False):
    checked=0
    for r in rows:
        issue,cycle=utc(r["issue_utc"]),utc(r["cycle_utc"])
        if cycle!=issue.replace(minute=0)-6*HOUR:
            raise ValueError("Issue cycle changed")
        url=r["inventory_url"] if weather else r["catalogue_url"]
        sha=r["inventory_sha256"] if weather else r["catalogue_sha256"]
        listed={p.findtext("{*}Key"):dict(etag=p.findtext("{*}ETag"),size=int(p.findtext("{*}Size")),
               last_modified=utc(p.findtext("{*}LastModified")))
               for p in ET.fromstring(source_hash(original,sha,url).read_bytes()).findall("{*}Contents")}
        parts=r["leads"] if weather else r["parts"]
        expected={18,42,66} if weather else set(range(6,85 if issue.minute else 79,6))
        if set(map(int,parts))!=expected:
            raise ValueError("Unexpected forecast lead roster")
        for part in parts.values():
            base="https://noaa-gfs-bdp-pds.s3.amazonaws.com/" if weather else GEFS
            key=part["url"].removeprefix(base)
            obj, idx=eligible(cycle,issue-timedelta(minutes=15),listed,key)
            if part["etag"]!=obj["etag"] or part["index_etag"]!=idx["etag"]:
                raise ValueError("Part ETag changed")
            source_hash(raw,part["index_sha256"],part["url"]+".idx")
            ranges=part["fields"].values() if weather else [part]
            for field in ranges:
                source_hash(raw,field["message_sha256"],part["url"])
                checked+=1
    return checked


def verify_uk_scores():
    new=records(OUT/"UK_RECOVERY_PREDICTIONS.csv")
    old=records(OLD_OUT/"AIRQ_ASTRA_V6_3_UK_DATASET_MANIFEST.csv")
    def keys(rows):
        return {(r["issue_utc"],r["site"],r["lead"]):(float(r["pm25"]),float(r["raw_gefs"])) for r in rows}
    prior=keys([r for r in old if r["year"] in ("2024","2025") and r["paired"]=="1"])
    if len(new)!=len(prior) or keys(new)!=prior:
        raise ValueError("Changed validation masks, values or predictors")
    for r in read("UK_RECOVERY_COEFFICIENTS.json"):
        if utc(r["train_end"]).year>=r["validation_year"]:
            raise ValueError("A fitting target overlaps validation")
    metrics=records(OUT/"UK_RECOVERY_METRICS.csv")
    for row in metrics:
        group=[r for r in new if row["year"] in ("pooled",r["year"]) and row["lead"] in ("all",r["lead"])]
        y=[float(r["pm25"]) for r in group]
        p=[float(r[row["method"]]) for r in group]
        c=[float(r["climatology"]) for r in group]
        limit=[float(r["station_train_p90"]) for r in group]
        errors=[a-b for a,b in zip(p,y,strict=True)]
        mse=fmean(e**2 for e in errors)
        mean_y=fmean(y)
        hits=sum(a>=t and b>=t for a,b,t in zip(p,y,limit,strict=True))
        fa=sum(a>=t and b<t for a,b,t in zip(p,y,limit,strict=True))
        check=dict(MAE=fmean(map(abs,errors)),RMSE=math.sqrt(mse),bias=fmean(errors),
                   pooled_R2=1-mse/fmean((v-mean_y)**2 for v in y),
                   mse_skill_vs_climatology=1-mse/fmean((a-b)**2 for a,b in zip(c,y,strict=True)))
        if (hits!=int(row["hits"]) or fa!=int(row["false_alarms"]) or
            any(not math.isclose(float(row[name]),value,abs_tol=1e-10) for name,value in check.items())):
            raise ValueError("Independent scoring verification failed")
    return dict(validation_rows=len(new), metrics_rows_recomputed=len(metrics), fitted_fold_leads=6)


def verify_cupig():
    summary=read("CUPIG_PAIRING_EXECUTION.json")
    public=records(OUT/"CUPIG_PAIRING_MANIFEST.csv")
    private=records(CACHE/"cupig_private_pairs.csv")
    counts=Counter()
    for r,p in zip(public,private,strict=True):
        if any(r[k]!=p[k] for k in r):
            raise ValueError("Public and local pairing masks differ")
        identity=(r["site"],r["issue_utc"],r["lead_h"])
        counts[identity]+=1
        chemistry=bool(p["raw_gefs_ug_m3"])
        weather=all(p[k] for k in ("u_m_s","v_m_s","pblh_m"))
        target=int(r["valid_hour_count"])>=18
        fields=dict(gefs_mask=chemistry,gfs_mask=weather,target_mask=target,all_sources_pair=chemistry and weather and target)
        end=utc(r["end_utc"])
        if (end-utc(r["start_utc"])!=24*HOUR or end-utc(r["issue_utc"])!=int(r["lead_h"])*HOUR or
            target!=bool(p["pm25_ug_m3"]) or any(int(r[k])!=int(v) for k,v in fields.items())):
            raise ValueError("Boundary or source mask verification failed")
    if (len(public)!=summary["scheduled_windows"] or len(counts)!=len(public) or
        sum(int(r["all_sources_pair"]) for r in public)!=summary["all_sources_pairs"] or
        summary["baseline_gate_pass"] or summary["models_fitted"]):
        raise ValueError("Unexpected Indian benchmark support or execution")
    return dict(manifest_rows=len(public),all_sources_pairs=summary["all_sources_pairs"],
                private_analysis_sha256=digest(CACHE/"cupig_private_pairs.csv"))


def run():
    start=perf_counter()
    registry=json.loads((ROOT/"V3A_EXPERIMENT_REGISTRY.json").read_bytes())
    prior=registry["v6_3_surface_development_benchmark"]["artifacts_sha256"]
    if any(digest(ROOT/name)!=sha for name,sha in prior.items()):
        raise ValueError("V6.3 precursor artifact changed")
    preserved=ancestors()
    uk_index=cache_index(CACHE/"uk_gefs")
    cupig_index=cache_index(CACHE/"cupig_gefs")
    gfs_index=cache_index(CACHE/"cupig_gfs")
    counts=dict(uk_gefs=verify_delivery(read("UK_ADDED_FORECAST_RECEIPTS.json"),uk_index,uk_index),
        cupig_gefs=verify_delivery(read("CUPIG_GEFS_RECEIPTS.json"),cache_index(OLD_CACHE/"india"),cupig_index),
        cupig_gfs=verify_delivery(read("CUPIG_GFS_RECEIPTS.json"),gfs_index,gfs_index,weather=True))
    station_index=cache_index(CACHE/"observations")
    for row in records(OUT/"UK_2022_DEFRA_SOURCE_RECEIPTS.csv"):
        source_hash(station_index,row["sha256"],row["url"])
    for name in ("UK_RECOVERY_PROTOCOL.json","CUPIG_PAIRING_PROTOCOL.json","PRINCETON_REFERENCE_PROTOCOL.json",
                 "PRINCETON_TN_REFERENCE_PROTOCOL.json"):
        sealed(name)
    result=dict(predecessor_v63_hashes_verified=len(prior),**preserved,forecast_message_hashes_verified=counts,
        new_aurn_annual_files_verified=3,uk=verify_uk_scores(),cupig=verify_cupig(),
        princeton_quarantined=read("PRINCETON_CLOCK_EXECUTION.json")["accepted_targets"]==0,
        independent_cohort_access=False,wall_seconds=perf_counter()-start)
    write_json(OUT/"V64_VERIFICATION.json",result)
    print(json.dumps(result))


if __name__=="__main__":
    run()
