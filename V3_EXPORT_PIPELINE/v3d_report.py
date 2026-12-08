"""Publish V3D scientific results, acquisition provenance and reproducibility receipts."""

from collections import Counter
import json
import shutil

from .contract import PRODUCTS, ROOT, digest, read_json, utc
from .v3a_dataset import atomic, csv_write
from .v3a_multiyear_baselines import csv_rows
from .v3a_residual import verify_seals
from .v3c_report import pct, table
from .v3d_gfs_source import CONFIG, OUT, logged_delivery


def publish(name, content):
    atomic(ROOT/name,content.rstrip()+"\n")
    atomic(OUT/name,content.rstrip()+"\n")


def row_score(row):
    if row is None:
        return "—"
    return f"{pct(row['skill'])} ({pct(row['ci_lo'])}, {pct(row['ci_hi'])})"


def main():
    config = read_json(CONFIG)
    acq_path, metrics = OUT/"acquisition.json", OUT/"metrics.csv"
    run = read_json(OUT/"run_receipt.json")
    schedule = read_json(OUT/"schedule.json")
    acq = read_json(acq_path)
    pilot = read_json(OUT/"pilot.json")
    if (digest(acq_path)!=run["acquisition_sha256"] or digest(metrics)!=run["results_sha256"] or
            digest(CONFIG)!=schedule["config_sha256"] or digest(OUT/"pilot.json")!=acq["pilot_sha256"]):
        raise ValueError("V3D run artifacts or configuration changed")
    verify_seals({ROOT/p:h for p,h in schedule["seals"].items()})
    source_rows = acq["rows"]
    original = [r for r in source_rows if logged_delivery(r,config)]
    complete = [r for r in source_rows if r["status"]=="MEASURED"]
    all_files = [f for r in source_rows for f in r["files"]]
    margins = [(utc(r["issue"])-utc(a["last_modified"])).total_seconds()/3600
               for r in original for a in r["delivery"]["assets"].values()]
    issue_table = table(("Year","Planned","Three subsets decoded","All three original deliveries evidenced"),[
        (year,*[sum(r["issue"].startswith(str(year)) for r in group) for group in (source_rows,complete,original)])
        for year in (2021,2022,2023)])
    payload = sum(f["bytes"] for f in all_files)
    metadata = sum(r.get("delivery",{}).get("bytes",0) for r in source_rows)
    pilot_original = sum(f["parity"]["bytes"] for r in pilot["rows"] for f in r["files"])
    cache_size = sum(p.stat().st_size for p in (OUT/"ncss").glob("*.nc"))
    parity_points = sum(f["parity"]["checked_points"] for r in pilot["rows"] for f in r["files"])
    max_wind = max(max(f["parity"]["max_abs_delta"][:2]) for r in pilot["rows"] for f in r["files"])
    max_rain = max(f["parity"]["max_abs_delta"][2] for r in pilot["rows"] for f in r["files"])
    attempts = Counter(str(code) for f in all_files for code in f.get("retries",[]))
    failure_types = Counter(r.get("error_type","transport or decoding") for r in source_rows if r["status"]!="MEASURED")
    adjustment = read_json(OUT/"acquisition_transport_adjustment.json") if (OUT/"acquisition_transport_adjustment.json").exists() else {}
    wall = acq["seconds"]+adjustment.get("previously_elapsed_s",0)+acq.get("repair_seconds",0)
    repair_note = (f"The alternate NCAR endpoint recovered {acq['repair_recovered']} of "
                   f"{acq['repair_attempted']} incomplete issues in {acq['repair_seconds']:.1f} s. "
                   if "repair_seconds" in acq else "")

    all_rows = csv_rows(metrics)
    diagnostics = read_json(OUT/"diagnostics.json")
    extension = OUT/"co_support_receipt.json"
    extension_note = ""
    if extension.exists():
        co = read_json(extension)
        co_metrics, co_cfg, co_acq = (OUT/f"co_support_{name}" for name in ("metrics.csv","config.json","acquisition.json"))
        if (digest(co_metrics)!=co["metrics_sha256"] or digest(co_cfg)!=co["config_sha256"] or
                digest(co_acq)!=co["acquisition_sha256"]):
            raise ValueError("CO coverage extension receipts changed")
        supplemental = csv_rows(co_metrics)
        all_rows.extend(supplemental)
        diagnostics.extend(co["diagnostics"])
        cohort = read_json(co_acq)
        co_bytes = sum(f["bytes"] for r in cohort["rows"] for f in r["files"])
        co_metadata = sum(r.get("delivery",{}).get("bytes",0) for r in cohort["rows"])
        co_support = [r for r in supplemental if r["fold"]=="fold_2022" and r["season"]=="all" and r["method"]=="bias"
                      and r["scope"]=="co_extended_delivery_evidenced"][0]
        extension_note = (f"The original 2022 CO fold had 31 delivery-evidenced fitting issues, below the fixed minimum of "
                          f"35. A coverage-triggered extension used the same configuration, adding only eligible 2021 "
                          f"training dates within GFS v16. Of {cohort['attempted_issues']} added issues, "
                          f"{cohort['complete_issues']} decoded and {cohort['original_evidenced_issues']} carried original "
                          f"delivery evidence. The delivery-evidenced 2022 CO fit had {co_support['fit_weather_origins']} "
                          f"issues and status `{co_support['status']}`. Both validation years keep their exact cohorts. "
                          f"The extension took {co['seconds']:.1f} s, including {co_bytes/1048576:.2f} MiB in regional "
                          f"subsets and {co_metadata/1048576:.2f} MiB in listings. "
                          f"[Extension specification]({OUT.relative_to(ROOT).as_posix()}/co_support_config.json)")
    rows = [r for r in all_rows if r["status"]=="MEASURED"]
    primary = [r for r in rows if r["method"]==config["primary_arm"] and r["season"]=="all"]
    qualifying = []
    for product in PRODUCTS:
        scope = "co_extended_delivery_evidenced" if extension.exists() and product=="CO" else "original_delivery_evidenced"
        groups = [[r for r in primary if r["scope"]==scope and r["fold"]==fold and r["product"]==product and
                   r["reference"] not in ("gfs_transport_rain","bias")] for fold in config["folds"]]
        if all(g and all(r["ci_lo"] and float(r["ci_lo"])>0 for r in g) for g in groups):
            qualifying.append(product)
    report = OUT.relative_to(ROOT).as_posix()
    primary_table = table(("Scope","Fold","Gas","Weather issues / all issues","Reference","MSE skill (95% bounds)"),[
        (r["scope"],r["fold"],r["product"],f"{r['validation_weather_origins']}/{r['validation_origins']}",
         r["reference"],row_score(r)) for r in primary if r["reference"] not in ("gfs_transport_rain","bias")]) if primary else "**NOT RUN.** The weather support gate prevented fitting."
    groups = [r for r in rows if r["reference"]=="lagged_era5" and r["season"]=="all"]
    ablation = table(("Scope","Fold","Gas","Wind vs lagged ERA5","Wind and rain vs lagged ERA5","Combined vs lagged ERA5","Added rain vs wind only"),[
        (scope,fold,gas,*[row_score(next((row for row in rows if row["scope"]==scope and row["fold"]==fold and
              row["product"]==gas and row["season"]=="all" and row["method"]==arm and row["reference"]==ref),None))
              for arm,ref in (("gfs_transport","lagged_era5"),("gfs_transport_rain","lagged_era5"),
                              ("lagged_era5_gfs","lagged_era5"),("gfs_transport_rain","gfs_transport"))])
        for scope,fold,gas in sorted({(r["scope"],r["fold"],r["product"]) for r in groups})]) if groups else "**NOT RUN.**"
    seasonal = [r for r in rows if r["method"]==config["primary_arm"] and r["reference"]=="lagged_era5" and r["season"]!="all"]
    season_table = table(("Scope","Season","Gas","2022 skill (95% bounds)","2023 skill (95% bounds)"),[
        (scope,season,product,*[row_score(next((r for r in seasonal if r["scope"]==scope and r["fold"]==year and
              r["product"]==product and r["season"]==season),None)) for year in config["folds"]])
        for scope,season,product in sorted({(r["scope"],r["season"],r["product"]) for r in seasonal})]) if seasonal else "**NOT RUN.**"
    shift_table = table(("Scope","Fold","Gas","East wind","North wind","Wind speed","Log rain","Target anomaly"),[
        (r["scope"],r["fold"],r["product"],*[f"{(valid['mean']-fit['mean'])/fit['sd']:+.2f}"
          if fit["sd"] else "—" for key,fit in r["feature_stats"]["fit"].items()
          for valid in (r["feature_stats"]["validation"][key],)]) for r in diagnostics]) if diagnostics else "**NOT RUN.**"
    decision = "CANDIDATE_FOR_INDEPENDENT_VALIDATION" if qualifying else "NO_PROMOTION"
    advice = ("Carry the qualifying pollutant into a preregistered independent replication. Retain complete original-object "
              "lineage for that replication and continue sealing 2024 and final until access is explicitly authorized.") if qualifying else (
              "Keep the frozen comparators and the NO₂ bias candidate. Give any follow-up weather budget to a bounded "
              "SO₂ ventilation and wet-removal test. First profile boundary-layer height, lower-tropospheric wind and full "
              "rain-episode coverage from the same prior cycles. Require replicated skill over lagged ERA5 and B3 before scaling.")
    publish("V3D_WEATHER_ANALYSIS.md",f"""# V3D archived weather forecasting

**{decision}.** {len(rows)} measured comparisons over the locked 2022 and 2023 folds. Qualifying gases under the full paired replication rule were {", ".join(qualifying) or "none"}.

## Source and historical availability

NOAA GFS produces four cycles per day. The product evaluated here is the 0.25° regular latitude–longitude output grid. NCAR GDEX lists three-hour leads through 240 h and twelve-hour leads through 384 h. NOAA operational dissemination can use a denser cadence. The experiment fixes 12 UTC on the day before each 00 UTC issue, with forecast hours 24, 72 and 120. Those valid times fall 12, 60 and 108 h into the five-day target. There is no evaluation at longer leads. [NOAA GFS products](https://www.nco.ncep.noaa.gov/pmb/products/gfs/) · [NCAR historical catalogue](https://gdex.ucar.edu/datasets/d084001/) · [NOAA operational upgrades](https://www.emc.ncep.noaa.gov/emc/pages/numerical_forecast_systems/gfs/implementations.php)

For each complete cycle, the NOAA NODD public bucket was queried for each required object key. The delivery-evidenced scope requires a contemporaneous single-part ETag and system `LastModified` for all three objects, at least 30 minutes before issue. For this scope the earliest and latest margins before issue were {min(margins,default=0):.2f} and {max(margins,default=0):.2f} hours. These are archival public-object timestamps. A record that an AirQ deployment received each object by issue was unavailable. A production schedule offers background context and supplies no predictor eligibility. [NOAA public distribution](https://registry.opendata.aws/noaa-gfs-bdp-pds/) · [AWS object metadata semantics](https://docs.aws.amazon.com/AmazonS3/latest/userguide/UsingMetadata.html)

The pilot checked {parity_points:,} regional grid points across nine forecast files against three indexed messages per original. Maximum differences were {max_wind:.3g} m/s for wind and {max_rain:.3g} kg/m² for rain. Regional mirror payloads were tied to original cycle, lead and field by these comparisons and metadata. Original bytes were spot-checked across the three years. Each subset was validated again from its sealed local file before fitting. The regional footprint has 432 quarter-degree points and the selected centers align exactly with the ERA5 crop. [Pilot and parity]({report}/pilot.json) · [Full acquisition ledger]({report}/acquisition.json)

{issue_table}

## Physical ablation and fixed support

The GFS predictors were mean zonal and meridional 10 m wind, mean wind speed and log-one-plus the sum of three non-overlapping 6 h precipitation fields. The decoder requires forecast type, coordinates, expected cycle and valid time, 10 m wind in m/s and exact precipitation accumulation bounds in kg/m². This rain sum measures 18 sampled hours in the target interval. It omits precipitation between those hours. Zero is valid. No future observed weather entered any arm. GFS transport and rain are proxies for dispersion and wet removal. Boundary-layer mixing, wind above the surface and an exact five-day precipitation total were unrun.

The five residual arms add bias only, lagged ERA5, GFS transport, GFS transport with rain, or lagged ERA5 plus both GFS groups. Ridge statistics are fitted on the same pre-cutoff released labels and complete weather dates within each scope. The frozen anchors are NO₂ B2, CO B0 and SO₂ B3. Test rows match V3C issue and mask fingerprints. Any unavailable GFS issue retains all matched cells and uses the same frozen anchor for every experimental arm. The underlying observations retain sign and physical units. SO₂ learns against the replayed B3 training residuals, which can attenuate increments when that baseline has already fitted the same labels.

{extension_note}

## Measure of incremental information

Skill is one minus the MSE ratio on identical targets. The 95% paired moving-block intervals use consecutive 15-day blocks retaining entire spatial maps. Seasonal groupings use the UTC midpoint of each target. Intervals are exploratory and unadjusted across arms, gases and seasons. The candidate rule requires the same gas to beat lagged ERA5 and all frozen controls in both folds with positive lower bounds. An operational claim would also require complete source lineage and downstream availability independent of the legacy ERA5 latency assumption.

{primary_table}

{ablation}

## Seasonal stability and distribution shift

The combined arm is compared with the same-fit lagged ERA5 arm. A dash represents an uncomputed or unavailable score or bound. Monsoon subgroups are small descriptive samples.

{season_table}

The table gives validation minus fit mean in fitting standard deviations, based on the actual eligible issue samples. Weather statistics use each gas-grid cell center within the domain. Target anomaly statistics use the fit harmonic climatology and signed target masks. Covariate drift and residual shifts do not identify changes in atmospheric causation or retrieval quality.

{shift_table}

## Costs and verification

The pilot took {pilot['seconds']:.1f} s and reused {len(pilot['reused_v3c_controls'])} V3C wind subsets as parser/grid controls. Indexed validation transferred {pilot_original/1048576:.2f} MiB including NOAA indices. Panel acquisition took {wall:.1f} s including any initial transport attempt and repairs. {repair_note}Decoded NetCDF subsets account for {payload/1048576:.2f} MiB, retained regional cache is {cache_size/1048576:.2f} MiB and S3 listings account for {metadata/1048576:.2f} MiB of payload. These totals exclude headers, error responses and uncommitted transfers. Retries recorded on successful regional requests were {dict(attempts) or 'zero'}. Incomplete issue receipts were {dict(failure_types) or 'zero'}. No full global files were downloaded. Matched validation took {run['seconds']:.1f} s on CPU including archive verification. The run verified {run['archive_rows']} pre-2024 product rows and {run['predecessor_seals']} predecessor seals. Frozen 2024 and locked final payloads remained outside the read scope. Neural training was unrun.

## Reproduction

Use the workspace virtual environment and run `python -m V3_EXPORT_PIPELINE.v3d_weather plan`, `python -m V3_EXPORT_PIPELINE.v3d_gfs_source pilot`, `python -m V3_EXPORT_PIPELINE.v3d_gfs_source acquire --workers {acq['workers']}`, `python -m V3_EXPORT_PIPELINE.v3d_gfs_source repair --workers 6` for a bounded retry of incomplete issues, and `python -m V3_EXPORT_PIPELINE.v3d_weather evaluate`. Run `python -m V3_EXPORT_PIPELINE.v3d_co_support` if the delivery-evidenced 2022 CO training gate triggers the extension. Finish with `python -m V3_EXPORT_PIPELINE.v3d_report`. Keep the subset cache, receipts, and schedule to resume. [Config](V3D_EXPERIMENT_CONFIG.json) · [Scored comparisons](V3D_EXPERIMENT_RESULTS.csv) · [Coefficients and shift diagnostics]({report}/diagnostics.json) · [Test log]({report}/tests_supported_final.log)
""")
    publish("V3D_RESEARCH_DECISION.md",f"""# V3D research decision

**{decision}.** Qualifying gases were {", ".join(qualifying) or "none"}. Neural training, longer-lead experiments, and final evaluation were unrun.

{advice}

[Analysis](V3D_WEATHER_ANALYSIS.md) · [Results](V3D_EXPERIMENT_RESULTS.csv)
""")
    for label in ("longer_weather_leads","neural_training","locked_final_evaluation","boundary_layer_ablation"):
        all_rows.append(dict(status="NOT RUN",method=label,scope="unrun"))
    csv_write(ROOT/"V3D_EXPERIMENT_RESULTS.csv",all_rows,list(dict.fromkeys(k for row in all_rows for k in row)))
    shutil.copyfile(ROOT/"V3D_EXPERIMENT_RESULTS.csv",OUT/"V3D_EXPERIMENT_RESULTS.csv")
    registry = ROOT/"V3A_EXPERIMENT_REGISTRY.json"
    entries = read_json(registry)
    entries["v3d_weather"] = dict(decision=decision,status="MEASURED" if rows else "NOT_RUN_COVERAGE",
         qualifying_products=qualifying,measured_rows=len(rows),run=report,config_sha256=digest(CONFIG),
         results_sha256=digest(ROOT/"V3D_EXPERIMENT_RESULTS.csv"),acquisition_sha256=digest(acq_path),
         original_delivery_evidenced_issues=len(original),nwp_complete_issues=len(complete),
         development_2024_access=False,final_access=False,neural_training=False)
    if extension.exists():
        entries["v3d_weather"]["co_support_receipt_sha256"] = digest(extension)
    atomic(registry,json.dumps(entries,indent=2)+"\n")
    for code in ("v3d_gfs_source.py","v3d_weather.py","v3d_report.py","v3d_co_support.py"):
        shutil.copyfile(ROOT/"V3_EXPORT_PIPELINE"/code,OUT/code)
    print(f"{len(rows)} measured comparisons, {len(original)} delivery-evidenced issues, {decision}",flush=True)


if __name__=="__main__":
    main()
