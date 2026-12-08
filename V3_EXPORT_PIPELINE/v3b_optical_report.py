"""Verify and publish bounded optical feasibility and matched scores."""

import json
import re
import shutil
from email.utils import parsedate_to_datetime

import numpy as np

from .contract import ROOT, PRODUCTS, digest, read_json
from .v3a_dataset import atomic, csv_write
from .v3a_multiyear_baselines import csv_rows
from .v3a_residual import verify_seals
from .v3b_optical import CONFIG, OUT, PILOT, asset_keys


def report(path, text):
    atomic(ROOT/path,text.rstrip()+"\n")
    atomic(OUT/path,text.rstrip()+"\n")


def table(cols, rows):
    return "\n".join(["| "+" | ".join(cols)+" |","|"+"---|"*len(cols),
                      *("| "+" | ".join(map(str,row))+" |" for row in rows)])


def pct(value):
    return f"{float(value)*100:+.2f}%" if value not in ("",None) else "—"


def replay_profile():
    records=[]
    for label in ("cold","warm"):
        path=OUT/label
        rec=read_json(path/"record.json")
        if (digest(path/"arrays.npz")!=rec["arrays_sha256"] or digest(path/"support.npz")!=rec["support_sha256"] or
                not read_json(OUT/f"{label}_validation.json")["ok"]):
            raise ValueError("Profile tile checksum or independent validation failed")
        records.append(rec)
    for name in ("arrays.npz","support.npz"):
        if digest(OUT/"cold"/name)!=digest(OUT/"warm"/name):
            with np.load(OUT/"cold"/name,allow_pickle=False) as a, np.load(OUT/"warm"/name,allow_pickle=False) as b:
                for field in a.files:
                    np.testing.assert_array_equal(a[field],b[field])
    ranges=re.findall(r"(?i)content-range:\s*bytes\s+(\d+)-(\d+)/",
                      (OUT/"cold_transport.log").read_text(encoding="utf-8-sig",errors="replace"))
    byte_count=sum(int(hi)-int(lo)+1 for lo,hi in ranges)
    storage=sum(p.stat().st_size for p in (OUT/"profile_cache").glob("*") if p.is_file())
    return records,len(ranges),byte_count,storage


def main():
    cfg=read_json(CONFIG)
    run=read_json(OUT/"run_receipt.json")
    ready=read_json(OUT/"availability.json")
    seal=read_json(OUT/"seal.json")
    if (digest(CONFIG)!=seal["config_sha256"] or digest(OUT/"availability.json")!=seal["availability_sha256"] or
            digest(OUT/"V3B_ABLATION_RESULTS.csv")!=run["results_sha256"]):
        raise ValueError("Experimental input or result seal changed")
    verify_seals({ROOT/p:h for p,h in seal["inputs"].items()})
    registry=ROOT/"V3A_EXPERIMENT_REGISTRY.json"
    history=read_json(registry)
    if digest(ROOT/"V3A_RESIDUAL_RESULTS.csv")!=history["residual_analysis"]["results_sha256"]:
        raise ValueError("The residual candidate control differs from its registry checksum")
    rows=csv_rows(OUT/"V3B_ABLATION_RESULTS.csv")
    groups={}
    for item in rows:
        key=(item["fold"],item["product"])
        fingerprint=tuple(item[k] for k in ("origins","valid_observations","mask_sha256","issue_sha256"))
        if groups.setdefault(key,fingerprint)!=fingerprint:
            raise ValueError("Comparison mismatches its matched optical support")
        item["scope"]="static_single_tile_spatial_transfer"
    if len(groups)!=6 or len(rows)!=run["comparisons"]:
        raise ValueError("Incomplete optical comparisons")
    primary=[r for r in rows if r["method"]=="geometry_optical" and r["reference"]=="geometry"]
    strong=[]
    for p in PRODUCTS:
        comparisons=[r for r in rows if r["product"]==p and r["method"]=="geometry_optical"]
        if all(r["ci_lo"] and float(r["ci_lo"])>0 for r in comparisons if r["reference"]!="local_bias"):
            strong.append(p)
    cold_warm,range_count,transfer,storage=replay_profile()
    report_dir=OUT.relative_to(ROOT).as_posix()
    profile=table(("Run","Seconds","Peak RSS MiB","Remote opens","Cache hits","Decoded downloaded pixels"),[
        (key,f"{r['seconds']:.2f}",f"{r['peak_rss_bytes']/1048576:.1f}",r["remote_asset_opens"],r["cache_hits"],
         r["downloaded_native_window_pixels"]) for key,r in zip(("Cold","Warm"),cold_warm,strict=True)])
    catalogue=[]
    season_counts=[]
    for lo,_ in cfg["dynamic_discovery"]:
        result=read_json(OUT/f"discovery_{lo[:10]}.json")
        items=result.get("items",[])
        season_counts.append(result.get("unique_acquisitions",0))
        catalogue.append((lo[:7],result["status"],len(items),result.get("unique_acquisitions","—"),
                          ",".join(sorted({row["properties"].get("s2:processing_baseline","unknown") for row in items})),f"{result['seconds']:.2f}"))
    dates=[parsedate_to_datetime(row["modified"]) for row in ready["receipts"].values()]
    contrast=table(("Fold","Gas","Scored issues","Valid cells × issues","Optical skill vs geometry","95% low","95% high"),[
        (r["fold"],r["product"],r["origins"],r["valid_observations"],pct(r["skill"]),pct(r["ci_lo"]),pct(r["ci_hi"])) for r in primary])
    status="BOUNDED_SIGNAL" if strong else "NO_REPLICATED_INCREMENTAL_SIGNAL"
    proposal=("Advance only to a bounded temporal panel for "+", ".join(strong)+" and reassess the case for model capacity."
              if strong else "Keep the V3A controls. Avoid statewide optical reconstruction and neural training on the available evidence. "
              "A future optical experiment would need a separately justified dynamic or multi-footprint hypothesis.")
    report("V3B_OPTICAL_FEASIBILITY.md",f"""# V3B bounded Sentinel-2 feasibility

**MEASURED** for native static context, live metadata discovery and cold/warm processing. **NOT RUN** for dynamic optical forecasting, statewide optical reconstruction and neural training.

## Availability and support

The study reused the independently validated December 2020 native 5 × 5 tile and six exact granules. Public HEAD checked {len(dates)} COG objects in {ready['head_seconds']:.2f} seconds. Every captured ETag from the original 36 native opens matched. Current object Last-Modified dates range from {min(dates):%Y-%m-%d} through {max(dates):%Y-%m-%d}. The map is frozen as of January 20, 2021. Both correction training and evaluation require the issue to be on or after that cutoff. The current public objects, original product IDs, acquisition and generation dates, and captured object identities provide retrospective archive-vintage evidence. They do not recover historical user-specific access logs or establish operational availability. [Object receipts]({report_dir}/availability.json) · [Public AWS archive](https://registry.opendata.aws/sentinel-2-l2a-cogs/)

Only NDVI and NDBI enter the optical predictor. The distinct optical indices use existing calibrated native-pixel area means and accepted-granule masks. NDMI is the sign inverse of NDBI under this schema. The frozen map can test persistent land-surface information. It cannot test new temporal information from crop, moisture or vegetation changes. No future observations or optical acquisitions are used.

## Measured resource envelope

The cold/warm replay uses one December granule and a 1 × 2 in-domain native window. Both output arrays and support arrays match exactly. Cold transport declared {range_count} ranges covering {transfer/1048576:.2f} MiB, including possible retransmitted bytes. The saved source cache occupies {storage/1048576:.2f} MiB. The warm run opened no remote asset. The optical evaluation recorded {run['scoring_seconds']:.2f} seconds including statistical control replays. These are local bounded measurements. [Cold receipt]({report_dir}/cold/record.json) · [Warm receipt]({report_dir}/warm/record.json)

{profile}

{table(("Discovery month","Status","STAC items","Unique acquisition timestamps","Processing baselines","Seconds"),catalogue)}

The two metadata queries use the same tile bounds and fixed July windows. Current catalogue detections are candidate counts, not validated issue-eligible granules. Baseline 04.00+ assets require the existing SAFE calibration and JP2 verification branch where specified by the asset resolver. Candidate registrations, cloud support, and exact historical object vintage still need individual checks for any dynamic run.

## Minimum scope for a more informative optical test

The static test used six already-cached granules, one 25-cell map, and 20 modeled cells. The scaled experiment to consider next would be a **dynamic panel**, with at least 24 consecutive five-day issues per validation year to supply four nominal 30-day origin blocks for overlapping composites. Each panel would need a separately supported causal training stretch and historically available changes in optical values. A 30-day compositing window over 24 five-day issues spans 145 acquisition days per evaluation year, before accounting for availability gaps. At the observed July cadence, that is about 33 candidate acquisitions per evaluation stretch on this footprint, plus training acquisitions. This is a planning count from two months of metadata. Coverage and JP2 throughput must be checked before budgeting dynamic reads. Predeclare geographically separated comparison panels before making statewide claims.

## Matched 5-day forecasting screen

Replayed the V3A controls from the sealed allowed gas archive and checked their frozen statewide metrics before selecting the optical footprint. Comparisons then use the exact same 20 predeclared tile cells, eligible validation issues, observed target masks and signed physical values within the footprint. The center column is a 5 km gap. The two strips exchange fitting and scoring roles so the spatial correction never learns target residuals from the strip it scores. The inherited controls use their original chronological fixed-grid history. All optical scaling and regression uses the correction’s training strip and allowed training dates. The physical target remains mol m⁻².

The main comparison is geometry plus optical versus geometry alone. Local intercept recalibration, the statewide NO₂ bias-only candidate, and the required B0/B2/B3 controls appear in the CSV. Confidence intervals use the locked 399 paired moving-origin-block draws. Both strips are retained together within each sampled issue. Nearby Sentinel‑5P cells can share source support across the strip gap. Inference is conditional on this fixed footprint and its limited spatial diversity. [All ablations](V3B_ABLATION_RESULTS.csv)

{contrast}

**Decision · {status}.** {proposal} [Research decision](V3B_RESEARCH_DECISION.md)

## Reproduce

Run from the workspace using .venv\\Scripts\\python.exe. Invoke module V3_EXPORT_PIPELINE.v3b_optical with metadata for initial acquisition, then run for matching and fitting. For a resume, keep the availability receipt and invoke run directly. Invoke V3_EXPORT_PIPELINE.v3b_optical_report to verify and publish. The saved PowerShell profile command reproduces the cold and cached validation in a fresh output directory. [Profile command]({report_dir}/profile.ps1) · [Configuration](V3B_EXPERIMENT_CONFIG.json) · [Run receipt]({report_dir}/run_receipt.json) · [Test log]({report_dir}/tests.log)
""")
    report("V3B_RESEARCH_DECISION.md",f"""# V3B optical research decision

**{status}.** The only fitted optical experiment is a 5-day static context screen with spatially disjoint correction fitting. It requires positive lower paired bounds against the geometry comparison and each required statistical reference in both validation years before advancing.

{contrast}

{proposal}

Dynamic optical forecasts, statewide optical forecasts and neural fitting are **NOT RUN**. [Feasibility and limitations](V3B_OPTICAL_FEASIBILITY.md)
""")
    results=ROOT/"V3B_ABLATION_RESULTS.csv"
    columns=list(rows[0])
    rows.extend(dict(status="NOT RUN",fold=f,product=p,horizon_days=5,method="dynamic_optical",
                     reference="geometry",scope="dynamic_panel") for f in cfg["folds"] for p in PRODUCTS)
    csv_write(results,rows,columns)
    audit=dict(status="MEASURED",archive_rows=run["verified_input_rows"],optical_objects=len(dates),
               scope="one sealed tile",protected_seals=run["preserved_seals"],development_2024_access=False,final_access=False)
    atomic(OUT/"outputs/metrics/data_audit.json",json.dumps(audit,indent=2))
    atomic(OUT/"outputs/logs/data_audit.md",
           f"# V3B scoped data audit\n\nVerified {audit['archive_rows']} pre-2024 product rows and {len(dates)} optical object receipts.\n")
    history["v3b_optical"]=dict(status="MEASURED",research_decision=status,measured_rows=run["comparisons"],
            dynamic_status="NOT RUN",neural_status="NOT RUN",statewide_status="NOT RUN",qualifying_products=strong,
            results_sha256=digest(results),config_sha256=digest(CONFIG),run=report_dir)
    atomic(registry,json.dumps(history,indent=2)+"\n")
    shutil.copyfile(results,OUT/"published_results.csv")
    print(f"{run['comparisons']} measured optical comparisons. {status}.")


if __name__=="__main__":
    main()
