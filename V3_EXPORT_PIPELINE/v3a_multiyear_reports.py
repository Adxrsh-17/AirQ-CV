"""Publish measured V3A reconstruction and evaluation receipts."""

from collections import Counter
import json
import math
import shutil

import numpy as np
from scipy.stats import spearmanr

from .contract import ROOT, PRODUCTS, digest, read_json, utc
from .v3a_dataset import HORIZONS, atomic, csv_write
from .v3a_multiyear import RUN, preflight
from .v3a_multiyear_baselines import PROTOCOL, combine, csv_rows, load_protocol


LINK = RUN.relative_to(ROOT).as_posix()
VERIFIED = RUN/"verified"
EVALUATION = RUN/"evaluation"
RESULTS = ROOT/"V3A_BASELINE_RESULTS_MULTYEAR.csv"


def publish_file(name, content):
    text = content.rstrip()+"\n"
    atomic(ROOT/name,text)
    atomic(RUN/"published"/name,text)


def table(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers),
                     *("| "+" | ".join(map(str,row))+" |" for row in rows)])


def num(value):
    return f"{float(value):.4g}" if value not in ("",None) else "—"


def pct(value):
    return f"{100*float(value):+.2f}%" if value not in ("",None) else "—"


def quality_report(plan, audit, integrity, executions):
    years = csv_rows(VERIFIED/"annual_quality.csv")
    annual = table(("Year","Gas","Verified windows","Valid %","Missing %","Negative %","Zero %","Median","Mean","SD","Status"),[
        [x["year"],x["product"],f"{x['verified_windows']}/{x['expected_full_windows']}",
         *[num(x[k]) for k in ("valid_pct","missing_pct","negative_pct","zero_pct","median","mean","std")],x["status"]]
        for x in years])
    alerts = "\n".join(f"- {x['product']} {x['earlier']}–{x['later']}. Median shift "
                       f"{num(x['median_delta_pooled_std'])} pooled SD, validity change "
                       f"{x['validity_delta_points']:+.2f} points, negative share change "
                       f"{x['negative_delta_points']:+.2f} points." for x in audit["annual_shifts"])
    season_file=VERIFIED/"seasonal_shift_diagnostics.csv"
    seasonal_evidence=""
    if alerts and season_file.is_file():
        seasons=csv_rows(season_file)
        seasonal_evidence=table(("Gas","Years","Season","Earlier windows","Later windows",
                                 "Validity change (points)","Median column change (mol m⁻²)"),
            [(x["product"],f"{x['earlier']}–{x['later']}",x["season"],x["earlier_windows"],x["later_windows"],
              num(x["validity_delta_points"]),num(x["median_delta"])) for x in seasons])
        seasonal_evidence+="\n\nThe eligible orbit inventory contains changing processor/algorithm mixtures. The observed shifts can reflect a combination of retrieval changes, sampling support, and atmospheric variation. These annual and same-season contrasts do not isolate the effects. [Seasonal contrasts]("+LINK+"/verified/seasonal_shift_diagnostics.csv) · [Copernicus processor documentation](https://sentiwiki.copernicus.eu/web/s5p-documents)"
    gas_config = read_json(RUN/"source_snapshot/pilot.json")["s5p"]
    definitions = table(("Gas","Verified OFFL Level‑3 collection","Source band"),[
        (p,gas_config[p]["collection"],gas_config[p]["band"]) for p in PRODUCTS])
    timing = sum(x["wall_seconds"] for x in executions)
    span=(utc(executions[-1]["end_utc"])-utc(executions[0]["start_utc"])).total_seconds() if executions else 0
    estimated = sum(x["serial_seconds"] for x in plan["preflight"]["estimate"].values())
    est_space = sum(x["stored_bytes"] for x in plan["preflight"]["estimate"].values())
    failed_attempts = Counter()
    for receipt in (RUN/"attempts").rglob("*.result.json"):
        attempt = read_json(receipt)
        if attempt["status"]=="FAILED":
            failed_attempts[attempt["error"].splitlines()[0]] += 1
    attempt_note = " ".join(f"{n} attempt{'s' if n!=1 else ''} reported {reason.rstrip('.')}."
                            for reason,n in failed_attempts.items())
    blocker_file = RUN/"source_lineage_blocker.json"
    blocker = ""
    blocker_note = ""
    if audit.get("lineage_repair"):
        recovery=read_json(RUN/"orbit_11246_followup/resolution.json")
        accepted=recovery["verified"]["n_valid_cells"]
        blocker=f"""## Recovered SO₂ interval

Earth Engine originally listed two nominal OFFL assets for orbit 11246. A separate live rendering of each candidate on the exact V3 grid found zero accepted cells in all five exported fields. The repaired [2019-12-12, 2019-12-17) SO₂ composite excludes both zero-support entries. It passed the original raster checks with {accepted:,} valid domain cells. The full candidate inventory, single-orbit payload hashes, and original failed attempt remain recorded. [Measured comparison]({LINK}/orbit_11246_followup/raster_comparison.json) · [Repaired interval receipt]({LINK}/orbit_11246_followup/resolution.json)

"""
    elif blocker_file.is_file():
        findings=read_json(blocker_file)
        blocker_note=findings["summary"]
        blocker=f"""## Source-lineage stop

{blocker_note} Both Earth Engine assets carry the same sensing interval, orbit, processor version and nominal quality, with different product-generation identifiers. Copernicus returned no exact OFFL matches and listed a later RPRO product for this orbit. The RPRO listing does not resolve the revision choice in the sealed Earth Engine OFFL recipe. The failed interval has no published raster. [Earth Engine candidate inventory]({LINK}/so2_2019-12-12_inventory_audit.json) · [Copernicus query receipts]({LINK}/cdse_orbit_11246_metadata.json) · [Source-lineage decision]({LINK}/source_lineage_blocker.json)

"""
    publish_file("V3A_MULTYEAR_DATA_QUALITY.md",f"""# V3A multiyear archive quality

**{audit['status']}.** {audit['rows'].get('MEASURED',0):,}/{audit['expected_rows']:,} product rows and {audit['verified_intervals']} complete intervals passed verification. The verified total includes {audit['new_verified']} new rows and {audit['reused_verified']} retained rows. Failed rows {audit['rows'].get('FAILED',0)}, interrupted or active rows {audit['rows'].get('INCONCLUSIVE',0)}, and rows awaiting submission {audit['rows'].get('NOT RUN',0)}. [Dataset manifest](V3A_MULTYEAR_DATASET_MANIFEST.csv) · [Validation receipt]({LINK}/verified/quality.json)

## Pilot and calendar integrity

All {integrity['verified_rows']} pilot rows, the sealed plan, the packed array checksum, and all six horizon joins reverified. The pilot required whole five-day intervals inside 2023. Its 72 windows ran from January 5 through December 31 exclusive on the calendar anchored to 2019-01-01. January 1–4 belong to the window starting 2022-12-31. December 31 belongs to the window ending 2024-01-05. Both cross-year windows are explicit reconstruction slots. The pilot used the July 4 outer and April 15 inner fitting cutoffs and independent train-only climatologies. [Pilot integrity receipt]({LINK}/pilot_integrity.json)

The common archive spans 2019-01-01 through 2024-12-30 exclusive. December 30 and 31, 2024 form a two-day tail outside the complete-window policy. Forecast targets are [issue + lead − 5 days, issue + lead). Annual statistics and validation scores use complete target intervals within their boundaries. [Protocol](V3A_EVALUATION_PROTOCOL.json) · [Usable origins by year and lead]({LINK}/verified/annual_usable_origins.csv) · [Exact joins]({LINK}/verified/forecast_pairs.csv)

## Scientific checks

{definitions}

The gas grid is EPSG:6933, 80 columns × 138 rows, with affine [5000, 0, 7355000, 0, -5000, 1715000]. Checks cover signed columns in mol m⁻², explicit validity masks, source inventories and positive contributor counts. ERA5 stays on its native 0.25° grid with 24 hourly contributors per daily field. Gas cell centers map to the native weather grid without interpolation. Weather days end 120 days before issue. Gas history applies the latest known Level‑3 processing time and a minimum ten-day lag. Original Level‑2 rejection reasons and exact historical publication times remain unavailable. This is a retrospective dataset.

{annual}

Negative and zero percentages use valid cells as the denominator. Pixel statistics cover verified in-domain samples. Unavailable archive rows contribute to incomplete temporal coverage. Distribution flags compare adjacent complete years using half a pooled SD in median, five percentage points in validity, or ten points in negative share.

{alerts or 'No threshold flags among verified complete-year comparisons.'}

{seasonal_evidence}

These descriptive checks identify shifts. Atmospheric variability, retrieval support, and processor or sampling changes can all affect the distributions. [Annual coverage and contributor counts]({LINK}/verified/annual_quality.csv) · [Processing versions]({LINK}/verified/annual_processing_inventory.csv)

{blocker}
## Reconstruction resources

The preflight estimated {estimated/3600:.2f} serial hours and {est_space/1048576:.1f} MiB for {plan['preflight']['pending_rows']:,} new rows. Recorded closed batches used {timing/3600:.3f} active hours across {span/3600:.3f} elapsed hours. Verified new raster responses transferred {audit['transport_bytes']/1048576:.2f} MiB and occupy {audit['new_row_bytes']/1048576:.2f} MiB with receipts. Earth Engine reported restricted mode. Requests ran serially with at most three attempts per row. Monitoring denied access to tagged compute usage, so EECU and billing remain inconclusive. {attempt_note} [Preflight]({LINK}/preflight.log) · [Monitoring receipt]({LINK}/eecu_early.json) · [Restricted mode](https://developers.google.com/earth-engine/guides/noncommercial_tiers#restricted_mode)
""")


def benchmark_ranking(rows):
    ranking=[]
    for p in PRODUCTS:
        for h in HORIZONS:
            candidates=[]
            for m in ("B0","B1","B2","B3","B4"):
                cohort=[r for r in rows if r["product"]==p and r["method"]==m and r["horizon_days"]==str(h)
                        and r["status"]=="MEASURED" and r["fold"] in ("fold_2022","fold_2023")]
                if len(cohort)==2:
                    weights=[int(r["valid_observations"]) for r in cohort]
                    rmse=math.sqrt(sum(w*float(r["rmse"])**2 for w,r in zip(weights,cohort))/sum(weights))
                    candidates.append((rmse,m,cohort))
            if candidates:
                rmse,m,cohort=min(candidates)
                ranking.append(dict(product=p,horizon_days=h,method=m,pooled_validation_rmse=rmse,
                                    positive_vs_B2_both_folds=all(float(r["skill_damped_persistence"])>0 for r in cohort)))
    return ranking


def lightgbm_report(protocol, results, ranking):
    leads = tuple(map(str,protocol["lightgbm_co_ablation"]["leads_days"]))
    co = [r for r in results if r["product"]=="CO" and r["method"]=="B4"
          and r["horizon_days"] in leads and r["status"]=="MEASURED"]
    scores = table(("Fold","Lead days","Origins","Skill vs B2","95% lower","95% upper"),
                   [(r["fold"],r["horizon_days"],r["origins"],pct(r["skill_damped_persistence"]),
                     pct(r["ci_damped_skill_lo"]),pct(r["ci_damped_skill_hi"])) for r in co]) if co else ""
    sections, importance = [], {}
    for fold in protocol["folds"]:
        tag = fold["id"]
        folder = EVALUATION/tag
        if not (folder/"completed.json").is_file():
            continue
        details = []
        for name,key,label in (("weather_skill_delta.csv","skill_era5_vs_no_era5","Native weather vs omitted"),
                               ("regional_weather_skill_delta.csv","skill_native_vs_state_mean_era5","Native weather vs state mean")):
            details.extend((r["horizon_days"],label,pct(r[key]),pct(r["ci_lo"]),pct(r["ci_hi"]))
                           for r in csv_rows(folder/name) if r["product"]=="CO" and r["method"]=="B4" and r["horizon_days"] in leads)
        details.extend((r["horizon_days"],r["variant"]+" vs full B4",pct(r["skill_vs_full_B4"]),pct(r["paired_lo"]),pct(r["paired_hi"]))
                       for r in csv_rows(folder/"co_ablation.csv"))
        diag=table(("Lead days","Matched comparison","Skill","95% lower","95% upper"),details)
        base=f"{LINK}/evaluation/{tag}"
        sections.append(f"### {tag}\n\n{diag}\n\n[Anomaly autocorrelation]({base}/co_autocorrelation.csv) · "
                        f"[Fit and validation errors]({base}/co_fit_vs_validation.csv) · [Feature gains]({base}/co_feature_gain.csv) · "
                        f"[Seasonal and regional errors]({base}/stratified_metrics.csv)")
        importance[tag]=csv_rows(folder/"co_feature_gain.csv")
    ranks=[]
    for a,b in (("fold_2022","fold_2023"),("fold_2023","development_2024")):
        if a in importance and b in importance:
            for h in leads:
                x,y=[{r["feature"]:float(r["gain_share"]) for r in importance[k] if r["horizon_days"]==h} for k in (a,b)]
                keys=sorted(x.keys()|y.keys())
                sx,sy=([m.get(f,0) for f in keys] for m in (x,y))
                score=float(spearmanr(sx,sy).statistic) if np.std(sx)>0 and np.std(sy)>0 else None
                ranks.append((h,a,b,num(score)))
    stability=table(("Lead days","Earlier fold","Later fold","Gain rank correlation"),ranks) if ranks else ""
    status="MEASURED" if co else "NOT RUN"
    preview="Use chronological 2022 and 2023 estimates to assess generalization. The 2024 benchmark is development evidence." if co else "The archive gate must pass before fitting. The earlier 2023 pilot remains exploratory."
    selection=f"[Lowest matched RMSE by pollutant and lead across 2022–2023]({LINK}/evaluation/pre2024_benchmarks.csv)" if ranking else ""
    publish_file("V3A_LIGHTGBM_ANALYSIS.md",f"""# V3A LightGBM CO analysis

**{status}.** {preview}

{scores}

Paired intervals resample contiguous issue blocks and retain entire spatial maps. Intervals are exploratory and unadjusted for multiplicity. Fixed variants test lagged weather, raw recent pollutant inputs beyond the B2 anchor, seasonal features, smaller trees, and pooling leads with a horizon indicator. Gain ranks measure fitted utility among correlated inputs. Fit-to-validation differences also reflect changes in target conditions. {selection}

{stability}

{chr(10).join(sections)}
""")


def publish():
    plan = preflight()[0]
    audit = read_json(VERIFIED/"quality.json")
    integrity = read_json(RUN/"pilot_integrity.json")
    executions = [read_json(p) for p in sorted(RUN.glob("execution_*.json"))]
    protocol = load_protocol()
    previous = RUN/"retained_2023_next_steps.md"
    if not previous.exists():
        shutil.copyfile(ROOT/"V3A_NEXT_STEPS.md",previous)
    publish_file("V3A_MULTYEAR_DATASET_MANIFEST.csv",(VERIFIED/"dataset_manifest.csv").read_text(encoding="utf-8"))
    quality_report(plan,audit,integrity,executions)
    flags = combine(EVALUATION,protocol,RESULTS)
    results = csv_rows(RESULTS)
    ranking = benchmark_ranking(results)
    if ranking:
        csv_write(EVALUATION/"pre2024_benchmarks.csv",ranking,list(ranking[0]))
    lightgbm_report(protocol,results,ranking)
    version = dict(dataset_version="airq-v3a-tn-offl-l3-multiyear-1", status=audit["status"], physical_recipe=plan["version"],
                   run_directory=LINK, grid=plan["grid"], weather_grid=plan["weather_grid"], start_inclusive=plan["since"],
                   requested_end_exclusive=plan["until_exclusive"], archive_tail=plan["trailing_partial"],
                   manifest_sha256=digest(ROOT/"V3A_MULTYEAR_DATASET_MANIFEST.csv"), plan_sha256=digest(RUN/"plan.json"),
                   audit_sha256=digest(VERIFIED/"quality.json"), lineage_repair=audit.get("lineage_repair"),
                   final_access=False, operational_forecast=False,
                   coverage=audit["rows"])
    publish_file("V3A_DATASET_VERSION.json",json.dumps(version,indent=2))
    neural_file = ROOT/"V3A_INITIAL_NEURAL_RESULTS.csv"
    neural_receipt = RUN/"neural/completed.json"
    if not neural_receipt.is_file():
        missing = [dict(product=p,horizon_days=h,status="NOT RUN",
                        detail="Requires completed multiyear benchmarks and evidence for a compact candidate")
                   for p in ("NO2","CO") for h in HORIZONS]
        csv_write(neural_file,missing,("product","horizon_days","status","mae","rmse","r2","skill_vs_B2","skill_vs_B4","n_valid","origins","detail"))
        publish_file("V3A_NEURAL_MODEL_DESIGN.md",f"""# V3A neural model decision

**PLANNED.** Reproducible residual evidence from the completed 2022 and 2023 folds is the entry condition. Start with a compact, causal mask-aware residual model for NO₂ and CO if the baselines leave predictable errors. Use lead-specific heads and anchor to the strongest statistically defensible control for each product. Evaluate SO₂ separately if its residual behavior warrants it.

Fit and stop on an inner chronological split. Fix the target masks and compare against B2 and B4 with paired origin blocks. Record parameters, training runtime, peak memory, checkpoints, and negative results. [Baseline evidence](V3A_BASELINE_RESULTS_MULTYEAR.csv) · [Initial neural results](V3A_INITIAL_NEURAL_RESULTS.csv)
""")
    folds=[]
    for fold in protocol["folds"]:
        receipt=EVALUATION/fold["id"]/"completed.json"
        folds.append(read_json(receipt) if receipt.is_file() else dict(status="NOT RUN",fold=fold))
    registry = dict(status=audit["status"], archive=audit["rows"], run=LINK, final_access=False,
                    plan_sha256=digest(RUN/"plan.json"), eval_protocol_sha256=digest(PROTOCOL),
                    statistical=dict(row_counts=flags,results_sha256=digest(RESULTS),folds=folds),
                    neural=read_json(neural_receipt) if neural_receipt.is_file()
                    else dict(status="NOT RUN",initial_metrics_sha256=digest(neural_file)))
    blocker_file=RUN/"source_lineage_blocker.json"
    if audit.get("lineage_repair"):
        registry["resolved_lineage_evidence"]=f"{LINK}/orbit_11246_followup/resolution.json"
    elif blocker_file.is_file():
        registry["blocking_evidence"]=f"{LINK}/source_lineage_blocker.json"
    publish_file("V3A_EXPERIMENT_REGISTRY.json",json.dumps(registry,indent=2))
    remaining=("Verify the rest of the sealed archive and fit the frozen statistical baselines."
               if not audit["complete"] else "Review the matched baseline results and CO residual diagnostics.")
    if not audit.get("lineage_repair") and blocker_file.is_file():
        remaining=("Establish the canonical OFFL revision for SO₂ orbit 11246 or approve a separately versioned orbit-revision policy. "
                   "Recheck the failed December 2019 interval under that decision before resuming the archive.")
    elif audit["rows"].get("FAILED"):
        remaining="Resolve the failed rows recorded in the manifest before model fitting."
    publish_file("V3A_NEXT_STEPS.md",f"""# V3A next steps

1. {remaining} [Archive quality](V3A_MULTYEAR_DATA_QUALITY.md) · [Experiment registry](V3A_EXPERIMENT_REGISTRY.json)
2. Assess generalization across 2022 and 2023. Use 2024 for the single frozen development comparison. [Evaluation protocol](V3A_EVALUATION_PROTOCOL.json) · [CO analysis](V3A_LIGHTGBM_ANALYSIS.md)
3. Review the residual evidence before a neural experiment. Preserve Sentinel‑2 for a separate, controlled V3B ablation. [Neural decision](V3A_NEURAL_MODEL_DESIGN.md)
""")


if __name__=="__main__":
    publish()
