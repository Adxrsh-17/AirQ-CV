"""Publish verified V3C experiments, source screens and research decisions."""

from collections import defaultdict
import json
import re
import shutil

from .contract import ROOT, digest, read_json
from .v3a_dataset import atomic, csv_write
from .v3a_multiyear_baselines import csv_rows
from .v3a_residual import verify_seals
from .v3c_predictability import CONFIG, OUT


def pct(x):
    return f"{float(x)*100:+.2f}%" if x not in ("",None) else "—"


def table(cols,rows):
    return "\n".join(["| "+" | ".join(cols)+" |","|"+"---|"*len(cols),
                      *("| "+" | ".join(map(str,row))+" |" for row in rows)])


def emit(name,text):
    atomic(ROOT/name,text.rstrip()+"\n")
    atomic(OUT/name,text.rstrip()+"\n")


def validate(rows):
    matched={}
    for row in rows:
        key=(row["fold"],row["product"],str(row["horizon_days"]))
        fingerprint=tuple(row[k] for k in ("origins","valid_observations","issue_sha256","mask_sha256"))
        if matched.setdefault(key,fingerprint)!=fingerprint:
            raise ValueError("Scoring cohorts differ between arms")
    return len(matched)


def joint(rows, opt=False):
    by=defaultdict(list)
    for row in rows:
        method=row["method"]
        if method in (("dynamic_optical",) if opt else ("long","weighted","quality","nonlinear")):
            by[row["product"],row["horizon_days"],method].append(row)
    return [list(key) for key,group in by.items() if {r["fold"] for r in group}=={"fold_2022","fold_2023"}
            and all(r["lo"] and float(r["lo"])>0 for r in group)]


def main():
    path=OUT/"predictions_scored.csv"
    receipt=read_json(OUT/"run_receipt.json")
    seal=read_json(OUT/"input_seal.json")
    if (digest(path)!=receipt["results_sha256"] or digest(CONFIG)!=seal["config_sha256"] or
            digest(ROOT/"V3_EXPORT_PIPELINE/v3c_predictability.py")!=seal["source_sha256"]):
        raise ValueError("Predictability output or config seal changed")
    verify_seals({ROOT/p:h for p,h in seal["inputs"].items()})
    source=read_json(OUT/"source_screen.json")
    weather=read_json(OUT/"gfs_subset_screen.json")
    plan=read_json(OUT/"dynamic_plan.json")
    if plan["experiment_config_sha256"]!=digest(CONFIG):
        raise ValueError("Dynamic plan does not match V3C configuration")
    dyn_file=OUT/"dynamic_evaluation.json"
    native_file=OUT/"dynamic_native_receipt.json"
    optical_failure=OUT/"dynamic_failure.json"
    if not dyn_file.is_file() and plan["status"]=="READY" and not optical_failure.is_file():
        raise ValueError("The authorized dynamic experiment has not finished")
    if dyn_file.is_file():
        dynamic=read_json(dyn_file)
    else:
        reason=read_json(optical_failure)["reason"] if optical_failure.is_file() else "Historical optical source gate failed."
        dynamic=dict(status="NOT RUN",coverage=[],rows=[],reason=reason)
    gas=csv_rows(path)
    if validate(gas)!=18 or (dynamic["rows"] and validate(dynamic["rows"])>6):
        raise ValueError("Missing cases or unexpected dynamic coverage")
    gas_pass=joint(gas)
    optical_pass=joint(dynamic["rows"],opt=True)
    diagnostics=read_json(OUT/"training_diagnostics.json")
    diagnostics_rows=[]
    coherence_rows=[]
    for value in diagnostics:
        a=value["availability"]
        diagnostics_rows.append((value["fold"],value["product"],a["age_median_days"],a["age_p90_days"],
                                 a["composite_metadata_complete"],f"{a['possible_fresher_pct']:.1f}%"))
        scores={(r["lag_days"],r["support"]):r["anomaly_r"] for r in value["coherence"]}
        coherence_rows.append((value["fold"],value["product"],*[f"{scores[k]:.3f}" for k in
            ((5,"all"),(5,"one_orbit_both"),(5,"three_plus_both"),(15,"all"),(30,"all"),(60,"all"))]))
    report=OUT.relative_to(ROOT).as_posix()
    full=read_json(OUT/"support_distribution.json")
    variation=[]
    for case in full:
        if case["horizon_days"]!=5:
            continue
        a,b=(next(r for r in case[phase] if r["support"]=="all") for phase in ("training","validation"))
        single,multiple=(next((r["baseline_rmse"] for r in case["validation"] if r["support"]==group),None)
                         for group in ("one_orbit","three_plus"))
        variation.append((case["fold"],case["product"],f"{a['anomaly_sd']:.4g}",f"{b['anomaly_sd']:.4g}",
                          f"{a['anomaly_mean']:.4g}",f"{b['anomaly_mean']:.4g}",
                          f"{single:.4g}" if single is not None else "—",
                          f"{multiple:.4g}" if multiple is not None else "—"))
    paired=defaultdict(list)
    for r in gas:
        ref=r["reference"]
        if ref in ("latest","long","weighted","quality") or r["method"]=="nonlinear" and ref==r["anchor"]:
            paired[r["product"],r["horizon_days"],r["method"],ref].append(r)
    repeated=[]
    for key,group in paired.items():
        if len(group)==2 and all(r["lo"] and float(r["lo"])>0 for r in group):
            repeated.append((*key,*[f"{pct(r['skill'])} ({pct(r['lo'])}, {pct(r['hi'])})" for r in group]))
    strongest=table(("Gas","Days","Arm","Reference","2022 skill (95% bounds)","2023 skill (95% bounds)"),repeated) if repeated else "No nested comparison had positive lower bounds in both folds."
    weighted_b2=table(("Fold","30-day NO₂ skill vs B2","95% lower","95% upper"),[
        (r["fold"],pct(r["skill"]),pct(r["lo"]),pct(r["hi"])) for r in gas
        if (r["product"],r["horizon_days"],r["method"],r["reference"])==("NO2","30","weighted","B2")])
    optical_table=table(("Panel","Scheduled","Catalogue items","Generation-covered","Pinned scenes","Vintage-supported","Native scenes read","Native-supported","Distinct clear scenes"),[
        (s["year"],s["issues"],s["catalogue_items"],s["generation_eligible_issues"],
         len(plan["groups"][str(s["year"])]["selected"]),sum(bool(x) for x in plan["groups"][str(s["year"])]["ledger"].values()),
         next((r.get("completed_scenes","—") for r in dynamic["coverage"] if r["year"]==str(s["year"])),"—"),
         next((r["supported"] for r in dynamic["coverage"] if r["year"]==str(s["year"]) and r.get("complete",True)),"—"),
         next((r["accepted_acquisitions"] for r in dynamic["coverage"] if r["year"]==str(s["year"]) and r.get("complete",True)),"—")) for s in source["optical"]])
    dyn_skill=table(("Fold","Gas","Scored issues","Valid cell issues","Dynamic vs support only","95% low","95% high"),[
        (r["fold"],r["product"],r["origins"],r["valid_observations"],pct(r["skill"]),pct(r["lo"]),pct(r["hi"]))
        for r in dynamic["rows"] if r["method"]=="dynamic_optical" and r["reference"]=="optical_support_only"])
    if not dynamic["rows"]:
        dyn_skill=f"**NOT RUN.** {dynamic.get('reason','The support gate did not pass.')}"
    costs=""
    if native_file.is_file():
        native=read_json(native_file)
        trace=OUT/"dynamic_partial_transport.log"
        if not trace.is_file():
            trace=OUT/"dynamic_transport.log"
        ranges=re.findall(r"(?i)content-range:\s*bytes\s+(\d+)-(\d+)/",trace.read_text(encoding="utf-8-sig",errors="replace"))
        transfer=sum(int(b)-int(a)+1 for a,b in ranges)
        costs=(f"Processed {native['scene_count']} distinct native scenes in {native['total_scene_seconds']:.1f} summed seconds "
               f"with {native['remote_native_opens']} native asset opens and {native['cache_bytes']/1048576:.1f} MiB of cache. "
               f"The saved trace contains {len(ranges)} byte ranges totaling {transfer/1048576:.1f} MiB of declared payload, including potential retransmissions. "
               +(f"Peak sampled working set was {native['peak_working_set_bytes']/1048576:.1f} MiB. " if native["peak_working_set_bytes"] else "")
               +f"[Native receipt]({report}/dynamic_native_receipt.json)")
    regional=read_json(OUT/"gfs_regional_profile.json")["results"]
    for row in regional:
        if row["status"]=="MEASURED" and digest(OUT/f"gfs_wind_{row['cycle']}.nc")!=row["sha256"]:
            raise ValueError("Regional weather feasibility sample changed")
    gfs=table(("Cycle UTC","Global object status","Global file bytes","Index status","Regional metadata status"),[
        (g["cycle"],g["file"]["status"],g["file"].get("content_length") or "—",
         g["inventory"]["status"],next(z["status"] for z in weather["metadata"] if z["cycle"]==g["cycle"])) for g in source["gfs"]])
    subset=table(("Cycle UTC","Wind subset status","Grid points","Bytes","Elapsed s"),[
        (r["cycle"],r["status"],r.get("points","—"),r.get("bytes","—"),f"{r['seconds']:.2f}") for r in regional])
    decision="NO_PROMOTION" if not (gas_pass or optical_pass) else "REPLICATED_CANDIDATE"
    guidance=("Prioritize an archived operational weather panel. The bounded regional GFS transport passed. Establish an auditable "
              "issue-time delivery bound and check precipitation intervals before fitting. Test short-lead transport and wet-removal "
              "predictors against the frozen controls and the five-day NO₂ bias candidate."
              if not (gas_pass or optical_pass) else
              "Replicate the qualifying candidate on a predeclared region and report its marginal benefit before increasing model capacity.")
    emit("V3C_PREDICTABILITY_ANALYSIS.md",f"""# V3C predictability and availability

**{decision}.** {len(gas)} measured statewide comparisons from 18 cases. Dynamic panel status is **{dynamic['status']}**. Data stayed within the pre-2024 chronological scope. [Decision](V3C_RESEARCH_DECISION.md) · [Results](V3C_EXPERIMENT_RESULTS.csv)

## What limits the current forecasts

All anomaly diagnostics below use the corresponding fold’s training labels available by cutoff and its training harmonic climatology. Sitewise temporal persistence is measured descriptively using the pooled same-cell pairs. Orbit counts can indicate differences in sampling reliability. They also change with weather and observation support and do not identify instrument noise. Independent swath-level or replicate retrievals would be required to estimate a retrieval-noise floor.

{table(("Fold","Gas","5d r","5d r, one orbit both","5d r, ≥3 both","15d r","30d r","60d r"),coherence_rows)}

Availability ages are measured from the last available composite start. The last column removes only the declared ten-day lag in a metadata sensitivity and still requires complete logged processing timestamps. It estimates where faster publication might matter. No score uses that relaxed policy.

{table(("Fold","Gas","Median age, days","90th percentile","Composites with complete processing metadata","Potential fresher cells"),diagnostics_rows)}

Validation effects are descriptive and do not enter fitting. The comparison below tracks training-to-validation anomaly distributions and error by held-out target contributor count. The previous matched CO analysis separately documented a skill reversal that remained after equalizing seasonal weights. Neither result isolates one causal source of drift.

{table(("Fold","Gas","Fit anomaly SD","Validation anomaly SD","Fit anomaly mean","Validation anomaly mean","Validation RMSE, one orbit","Validation RMSE, ≥3 orbits"),variation)}

[Training semivariance and timings]({report}/training_diagnostics.json) · [Support and distribution diagnostics]({report}/support_distribution.json) · [CO year/season analysis](V3A_RESIDUAL_ANALYSIS.md)

## Matched gas experiments

Compare latest anomaly and age, a 60-day mean of released histories, a contributor-count-weighted replacement, additional support/age features, and a fixed nonlinear expansion of those features. Fit all arms using the same train-standardized ridge family and the same near-term controls. The weighted mean caps orbit weights at four. Nonlinear terms include a signed quadratic and an interaction with the number of available history windows. There was no validation-dependent tuning. B3-anchored SO₂ uses in-sample training residuals. Out-of-time scores remain held out, but this fitting choice can attenuate apparent incremental effects.

Every gas comparison preserves identical issues, targets and observed masks. Skill is one minus the ratio of paired mean squared errors. The locked paired moving-block intervals retain whole spatial maps and use 15-day blocks at 5- and 15-day leads and 30-day blocks at the 30-day lead. Only an improvement with positive lower bounds against the required frozen controls, the bias comparator and the relevant nested arm in both years can advance. These exploratory bounds are unadjusted for the number of comparisons. An inconclusive capacity probe cannot rule out all nonlinear models.

{strongest}

The weighted 30-day NO₂ model changed sign against the frozen B2 across years.

{weighted_b2}

Qualifying gas probes under the full rule were {', '.join(map(str,gas_pass)) or 'none'}. The known five-day NO₂ bias-only comparison is retained as a calibration control.

## Dynamic Sentinel-2 feasibility and test

The temporal hypothesis is that changes in NDVI and NDMI capture slow land-surface variation independent of seasonality and fixed cell effects. The panel prespecified native NDMI before raster acquisition. It uses the same bands as the NDBI named in the original screen, with the sign reversed. Candidate selection used acquisition, generation, exact public object identity and vintage before raster acquisition. The fixed 1 × 2 footprint had 24 scheduled consecutive five-day issues per panel. Raster acquisition stopped after the completed training panel fell below the minimum 12 supported issues and three distinct clear acquisitions. The 2022 support scan was already complete. A dash in the table marks unmeasured native support in the unprocessed panel. The planned score compares 2021-centered anomalies with support-only and local seasonal controls and preserves the same physical targets, issues and masks with 30-day paired blocks.

{optical_table}

{costs}

{dyn_skill}

These data are limited to two cells, one matching season per year, and different Sentinel-2 processing baselines. Short 2021 fitting support and possible calibration or cloud shifts constrain any claim of temporal transfer. These measurements cannot establish statewide optical skill or operational availability. [Metadata screen]({report}/source_screen.json) · [Exact panel and availability ledger]({report}/dynamic_plan.json) · [Panel config]({report}/optical_panel_config.json)

## Alternative forecast inputs and resource priority

The official GFS archive covers the required historical cycle years. The bounded probe checked one previous-day 18 UTC operational cycle per year and obtained only regional 10 m u/v wind subsets. It verified returned model reference time, +24 h valid time, height, coordinates, finite samples and m/s units. A transient HTTP 429 recovered on the one retried subset. The listed cycle and nominal lead establish a candidate forecast vintage. A historical release receipt or defensible documented delivery bound is still needed before treating that cycle as issue-available.

{gfs}

{subset}

Short-horizon transport, mixing, and wet removal offer a more direct hypothesis than widening the current model. Once release timing is resolved, use prior-cycle wind and precipitation aggregated over the actual issue and target windows. Compare with the existing lagged ERA5 and strongest gas controls, with the same 2022–2023 masks. The local gas screen took {receipt['wall_seconds']:.1f} seconds including archive checks. The opening-issue source metadata scan took {source['seconds']:.1f} seconds, and the full optical source selection took {plan['seconds']:.1f} seconds. [Official historical GFS catalogue](https://gdex.ucar.edu/datasets/d084001/) · [Measured regional profile]({report}/gfs_regional_profile.json)

## Reproduction

Use .venv\\Scripts\\python.exe from the workspace. Run V3_EXPORT_PIPELINE.v3c_predictability, V3_EXPORT_PIPELINE.v3c_source_screen, V3_EXPORT_PIPELINE.v3c_weather_screen and V3_EXPORT_PIPELINE.v3c_weather_sample as modules. Use V3_EXPORT_PIPELINE.v3c_dynamic with plan and compile. The training gate prevents the evaluate stage from fitting when the receipt records insufficient clear support. Keep the verified cache and receipts for resumption. Invoke V3_EXPORT_PIPELINE.v3c_report to validate and publish. [Frozen config](V3C_EXPERIMENT_CONFIG.json) · [Archive verification]({report}/run_receipt.json) · [Test log]({report}/tests_dynamic.log)
""")
    emit("V3C_RESEARCH_DECISION.md",f"""# V3C research decision

**{decision}.** Qualifying gas probes {len(gas_pass)}. Qualifying dynamic optical probes {len(optical_pass)}. Neural training, statewide optical reconstruction, and GFS forecasting are **NOT RUN**.

{guidance}

[Evidence and costs](V3C_PREDICTABILITY_ANALYSIS.md) · [Measured results](V3C_EXPERIMENT_RESULTS.csv)
""")
    combined=[dict(**r,scope="statewide_causal_gas") for r in gas]+[dict(**r,scope="bounded_dynamic_optical") for r in dynamic["rows"]]
    for method in ("statewide_optical","neural","gfs_forecast"):
        combined.append(dict(status="NOT RUN",method=method,scope="unrun"))
    if not dynamic["rows"]:
        combined.append(dict(status="NOT RUN",method="dynamic_optical",scope="bounded_dynamic_optical"))
    csv_write(ROOT/"V3C_EXPERIMENT_RESULTS.csv",combined,list(combined[0]))
    shutil.copyfile(ROOT/"V3C_EXPERIMENT_RESULTS.csv",OUT/"V3C_EXPERIMENT_RESULTS.csv")
    registry=ROOT/"V3A_EXPERIMENT_REGISTRY.json"
    contents=read_json(registry)
    contents["v3c_predictability"]=dict(status="MEASURED",decision=decision,gas_rows=len(gas),optical_rows=len(dynamic["rows"]),
        optical_status=dynamic["status"],neural_status="NOT RUN",run=report,config_sha256=digest(CONFIG),
        results_sha256=digest(ROOT/"V3C_EXPERIMENT_RESULTS.csv"),development_2024_access=False,final_access=False)
    atomic(registry,json.dumps(contents,indent=2)+"\n")
    print(f"{len(gas)} statewide comparisons, {len(dynamic['rows'])} dynamic optical comparisons. {decision}.")


if __name__=="__main__":
    main()
