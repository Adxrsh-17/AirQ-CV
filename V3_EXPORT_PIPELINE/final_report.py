"""Consolidate permitted evidence and publish the frozen AirQ-Astra forecast handoff."""

from collections import Counter
import json
import shutil

from .contract import PRODUCTS, ROOT, digest, read_json
from .final_forecast import CONFIG, OUT, open_bundle
from .v3a_dataset import HORIZONS, atomic, csv_write
from .v3a_multiyear_baselines import csv_rows
from .v3a_residual import EVAL, verify_seals
from .v3c_report import pct, table

PHASES = (
    ("V3A_RESIDUAL","V3A_RESIDUAL_RESULTS.csv"),
    ("V3B","V3B_ABLATION_RESULTS.csv"),
    ("V3C","V3C_EXPERIMENT_RESULTS.csv"),
    ("V3D","V3D_EXPERIMENT_RESULTS.csv"),
    ("V3E","V3E_EXPERIMENT_RESULTS.csv"),
    ("V3F","V3F_EXPERIMENT_RESULTS.csv"),
)


def emit(name,content):
    atomic(ROOT/name,content.rstrip()+"\n")
    atomic(OUT/name,content.rstrip()+"\n")


def benchmark(config):
    fold_rows, records, strata = {}, [], {}
    for fold in config["selection_folds"]:
        parent=EVAL/fold
        source=parent/"baseline_results.csv"
        raw=csv_rows(source)
        fold_rows[fold]={(r["product"],r["horizon_days"],r["method"]):r for r in raw}
        records.extend(dict(stage="V3A_BENCHMARK",source=source.relative_to(ROOT).as_posix(),fold=fold,scope="statewide_common_mask",
                            selected=r["method"]==config["selection"][r["product"]][r["horizon_days"]],
                            reference="B2",skill=r["skill_damped_persistence"],ci_lo=r["ci_damped_skill_lo"],
                            ci_hi=r["ci_damped_skill_hi"],**r) for r in raw)
        path=parent/"stratified_metrics.csv"
        group=[r for r in csv_rows(path) if r["method"] in ("B0","B2","B3") and r["slice"].startswith(("season_","region_"))]
        strata[fold]={(r["product"],r["horizon_days"],r["method"],r["slice"]):r for r in group}
        records.extend(dict(stage="V3A_STRATA",source=path.relative_to(ROOT).as_posix(),fold=fold,scope=r["slice"],
                            selected=r["method"]==config["selection"][r["product"]][r["horizon_days"]],**r) for r in group)
    return fold_rows,records,strata


def directions(strata,prod,lead,method,refs):
    count=Counter()
    for (p,h,m,tag),row in strata.items():
        if (p,h,m)==(prod,str(lead),method):
            count[tag.split("_")[0]]+=int(all(float(row["rmse"])<float(strata[p,h,ref,tag]["rmse"]) for ref in refs))
    return f"{count['season']}/4 seasons, {count['region']}/4 regions"


def main():
    config = read_json(CONFIG)
    source=read_json(OUT/"input_seal.json")
    protected={ROOT/path:h for path,h in source["inputs"].items()}
    verify_seals(protected)
    model,bundle=open_bundle(OUT/"bundle")
    receipt=read_json(OUT/"build_receipt.json")
    profile=read_json(OUT/"profile.json")
    if (digest(CONFIG)!=bundle["config_sha256"] or digest(CONFIG)!=source["config_sha256"] or
            digest(ROOT/config["independent_protocol"])!=bundle["protocol_sha256"] or
            digest(OUT/"bundle/bundle.json")!=profile["bundle_receipt_sha256"] or
            digest(OUT/"benchmark_replay.csv")!=receipt["replay_sha256"] or
            digest(OUT/"uncertainty_transfer.csv")!=receipt["uncertainty_sha256"]):
        raise ValueError("Final bundle or evaluation protocol seal differs")
    fold_rows, records, strata=benchmark(config)
    for stage,filename in PHASES:
        for row in csv_rows(ROOT/filename):
            if row.get("fold") not in ("",None,*config["selection_folds"]):
                raise ValueError(f"Unexpected phase outside the development folds in {filename}")
            record=dict(row)
            # Preserve phase-native names while exposing shared columns for simple filtering.
            record["evidence_kind"]=("source_feasibility" if stage=="V3F" or row.get("status")!="MEASURED" else "forecast_comparison")
            record.update(stage=stage,source_stage=row.get("stage",""),source=filename,selected=False,
                          origins=row.get("origins",row.get("n_origins","")),
                          valid_observations=row.get("valid_observations",row.get("n_cells","")),
                          ci_lo=row.get("ci_lo",row.get("lo","")),ci_hi=row.get("ci_hi",row.get("hi","")))
            records.append(record)
    calibration=csv_rows(OUT/"uncertainty_transfer.csv")
    records.extend(dict(stage="FINAL_UNCERTAINTY",scope="2022_to_2023_transfer",status="MEASURED",
                        source=(OUT/"uncertainty_transfer.csv").relative_to(ROOT).as_posix(),
                        valid_observations=r["cells"],**r) for r in calibration)
    measured=csv_rows(OUT/"benchmark_replay.csv")
    records.extend(dict(stage="FINAL_REPLAY",status="MEASURED",scope="statewide_common_mask",
                        source=(OUT/"benchmark_replay.csv").relative_to(ROOT).as_posix(),selected=True,**r) for r in measured)
    output=ROOT/"AIRQ_ASTRA_CONSOLIDATED_RESULTS.csv"
    csv_write(output,records,list(dict.fromkeys(k for r in records for k in r)))
    shutil.copyfile(output,OUT/output.name)
    rows=[]
    for product in PRODUCTS:
        for lead in HORIZONS:
            name=config["selection"][product][str(lead)]
            a,b=(fold_rows[fold][product,str(lead),name] for fold in config["selection_folds"])
            annual_coverage=next(r for r in calibration if r["product"]==product and int(r["horizon_days"])==lead and r["season"]=="all")
            rows.append((product,lead,name,f"{float(a['rmse']):.7g}",f"{float(b['rmse']):.7g}",
                         pct(a["skill_climatology"]),pct(b["skill_climatology"]),f"{100*float(annual_coverage['coverage']):.1f}%"))
    summary=table(("Product","Days","Frozen","2022 RMSE","2023 RMSE","2022 skill vs B0","2023 skill vs B0","2023 band coverage"),rows)
    short=[]
    for product,lead,name,refs in (("NO2",5,"B2",("B0",)),("NO2",10,"B2",("B0",)),("NO2",15,"B2",("B0",)),
                                   ("SO2",5,"B3",("B0","B2")),("SO2",10,"B3",("B0","B2")),("SO2",30,"B3",("B0","B2"))):
        short.append((product,lead,name,*[directions(strata[f],product,lead,name,refs) for f in config["selection_folds"]]))
    robust=table(("Product","Days","Challenger","2022 directional wins","2023 directional wins"),short)
    path=OUT.relative_to(ROOT).as_posix()
    annual=[r for r in calibration if r["season"]=="all"]
    coverage_min=min(float(r["coverage"]) for r in annual)*100
    coverage_max=max(float(r["coverage"]) for r in annual)*100
    under85=sum(float(r["coverage"])<.85 for r in annual)
    unsupported=sum(not r["ci_lo"] for r in annual)
    worst=min(annual,key=lambda r:float(r["coverage"]))
    worst_delta=max(abs(float(r["rmse"])-float(r["original_rmse"])) for r in measured)
    selected=profile["timing"]["selected_only"]
    instrument=profile["timing"]["with_controls"]
    peak=profile["peak_process_working_set_bytes"]
    peak_text=f"{peak/1048576:.1f} MiB process peak working set" if peak is not None else "process peak working set unavailable"
    fallback=profile["missingness"]["gas_and_weather_absent"]["finite_cells"]
    support=read_json(OUT/"calibration_support_audit.json") if (OUT/"calibration_support_audit.json").exists() else measured
    support_fallbacks=sum(int(r["scored_fallback_cells"]) for r in support)
    python_command=r".\.venv\Scripts\python.exe"
    rebuild_file=OUT/"reproducibility.json"
    rebuild=read_json(rebuild_file) if rebuild_file.exists() else None
    reproducibility=(f"A separate rebuild took {rebuild['rebuild_seconds']:.1f} s and produced bitwise-identical model arrays "
                     f"and an identical uncertainty-transfer CSV. [Rebuild check]({path}/reproducibility.json)" if rebuild else "")
    emit("AIRQ_ASTRA_FINAL_MODEL.md",f"""# AirQ-Astra final forecasting system

**Frozen, reproducible and ready for target-free inference. Independent confirmation remains locked.** The selected system uses NO₂ B2 at 5, 10 and 15 days, CO B0 at every lead, SO₂ B3 at five days, and B0 for the remaining cases.

## Matched development evidence

The target is the signed Sentinel-5P column in mol/m² on the sealed 5 km Tamil Nadu equal-area grid. Every target is a five-day average over `[issue + lead − 5d, issue + lead)`. The package replayed all {receipt['replays']} selected case-fold results using the same support. The largest absolute replay RMSE difference was {worst_delta:.3g} mol/m². B0 is harmonic climatology, B2 adds a damped released-gas anomaly, and B3 adds the existing Ridge residual to B2. Numerical scores come from the permitted 2022–2023 folds. 2024 evidence stayed frozen. [Replay]({path}/benchmark_replay.csv) · [Locked V3A protocol](V3A_EVALUATION_PROTOCOL.json)

{summary}

NO₂ B2’s 5–15 day gains repeat by year and are positive in every region. At least one fold’s paired interval excludes zero at each of these leads. Beyond 15 days, replicated effects are negligible or the 120-day interval is unsupported. For CO, B0 wins at short leads and remains within the practical tie range of B2 at longer leads. B4’s strong isolated CO scores reversed across years. SO₂ B3’s five-day gains repeat against B0 and B2, with ordinary paired intervals against B2 still crossing zero. At 10 and 30 days, B3’s repeated point gain had weaker 2023 seasonal support. Longer SO₂ B3 gains changed sign or were inconclusive. The five-day Ridge is a provisional selection and does not establish independent superiority. [Measured baseline and strata](AIRQ_ASTRA_CONSOLIDATED_RESULTS.csv)

{robust}

| Phase | Decision relevant to the freeze |
|---|---|
| V3A | The chronological residual and LightGBM probes did not establish durable gains over the product-specific controls. |
| V3B | Static optical correction did not replicate on its bounded footprint. |
| V3C | Longer gas histories did not advance against frozen controls. Dynamic optical input fell below clear-training support. |
| V3D | SO₂ GFS assistance versus B3 was positive by point estimate in both years. Its 2023 interval crossed zero. |
| V3E | Full-window rain added +0.03% and −0.01% MSE skill over V3D. The full atmospheric arms lacked coverage. |
| V3F | The CAMS catalogue had zero full-window causal vintages across 144 issues. Forecast scoring was unrun. |

The consolidated CSV preserves method, fold, support scope and status. Footprint-only, statewide, and source feasibility rows represent different experiments. Numerical ranks use the matched statewide benchmark. Each prior comparison remains traceable to its source.

## Frozen implementation and uncertainty

The numerical bundle contains the training harmonic coefficients, per-product and lead B2 decay, one SO₂ Ridge fit with its frozen median/indicator preprocessing, standardization and weights, and empirical error radii. Training reuses source-verified 2019–2023 inputs and labels released by the 2024-01-01 cutoff. The SO₂ Ridge uses `alpha={bundle['fit_diagnostics']['ridge']['alpha']:g}`, selected by the existing chronological inner rule. The standard forecast accepts a sealed, target-free issue snapshot. It validates gas release timestamps, forecast cadence, weather interval and data hashes. Missing gas falls back to B0 in B2. Missing or invalid ERA5 falls back to B2 and then B0 if the cell also lacks gas. B3 handles missing gas through its fitted median and indicators when weather is present. Outside-domain cells remain missing. Outputs keep signed values.

The fitted interval radius pools pre-2024 out-of-fold absolute residuals where the selected method ran. The calibration support audit found {support_fallbacks} fallback cells in the selected archived comparisons. To check transfer, the 2022 radius was fixed at the empirical 90th percentile and evaluated on 2023. Coverage across the 18 cases ranged from **{coverage_min:.1f}% to {coverage_max:.1f}%**. The weakest case was {worst['product']} at {worst['horizon_days']} days. {under85} cases fell below 85%. The locked moving-origin block design withheld {unsupported} overall transfer intervals for inadequate support. The interval is a cell-marginal historical error band and provides no simultaneous spatial or future coverage guarantee. Fallback cells carry no interval. [Coverage, seasonal transfer and widths]({path}/uncertainty_transfer.csv)

## Runtime, resilience and readiness

The build verified {receipt['archive_rows']} permitted product rows and {receipt['predecessor_seals']} predecessor seals in {receipt['seconds']:.1f} s. The fitted bundle occupies {profile['package_bytes']/1048576:.2f} MiB and the synthetic issue snapshot occupies {profile['snapshot_bytes']/1024:.1f} KiB. On this CPU with two numerical threads, the 18-map inference had median {selected['median_ms']:.2f} ms and p95 {selected['p95_ms']:.2f} ms over {selected['repeats']} warmed calls. With all B0/B1/B2 controls it had p95 {instrument['p95_ms']:.2f} ms. The target-free profiling process recorded {peak_text} and {profile['traced_inference_peak_bytes']/1048576:.2f} MiB of traced peak allocation for the control-inclusive invocation. These timings exclude archive reads, network acquisition and output compression. Package reload reproduced the predictions exactly. The all-missing stress produced {fallback:,} finite in-domain pollutant–lead cells through fallback, and a misdated weather interval was rejected. [Profile]({path}/profile.json)

{reproducibility}

The engine and numerical test statistic passed synthetic readiness checks. The independent target store has not been opened. Final execution requires an explicitly authorized unseen archive, complete issue and target support for the 120-day block design, sealed forecasts and audited original source-vintage receipts. Current retrospective gas and ERA5 lag rules do not establish historical delivery at issue time. The system forecasts satellite columns. AQI, surface concentration and live performance remain outside this validation. [Independent protocol](AIRQ_ASTRA_INDEPENDENT_EVALUATION_PROTOCOL.md)

## Reproduction

Run from the workspace root in PowerShell with the existing virtual environment.

```powershell
$py = "{python_command}"
$run = "{path}"
& $py -m V3_EXPORT_PIPELINE.final_fit
& $py -m V3_EXPORT_PIPELINE.final_profile
& $py -m V3_EXPORT_PIPELINE.final_forecast --bundle "$run/bundle" --issue "$run/synthetic_issue" --out "$run/forecast_preview" --controls
& $py -m V3_EXPORT_PIPELINE.final_report
```

The fit command verifies and reuses the existing bundle. Use `final_fit --output <fresh directory>` with the same module invocation for a clean reconstruction. The example shifts an approved historical input snapshot and its relative receipt timings to a synthetic calendar date. Use a fresh output directory on each run. Each input directory contains `issue.json` and `inputs.npz`. Arrays are `history` in mol/m², `ages` in days from the composite start, and `released` in Unix UTC seconds. Their order is product, row, column. Unavailable cells use NaN gas and −1 times. An optional seven-field ERA5 tensor uses the native grid and the manifest's ordered variables, with issue-time interval and availability metadata. External inputs include a sealed `lineage.json` tied to the issue date and input digest. The supplying process authenticates its source-vintage contents. The forecast manifest records the snapshot and model hashes, grid, interval timestamps, units and method codes. [Frozen config](AIRQ_ASTRA_FINAL_CONFIG.json) · [Numerical bundle]({path}/bundle/bundle.json) · [Regression suite]({path}/tests_final.log)
""")
    shutil.copyfile(CONFIG,OUT/CONFIG.name)
    shutil.copyfile(ROOT/config["independent_protocol"],OUT/config["independent_protocol"])
    implementation={}
    for name in ("final_forecast.py","final_fit.py","final_profile.py","final_confirmation.py","final_report.py"):
        shutil.copyfile(ROOT/"V3_EXPORT_PIPELINE"/name,OUT/name)
        implementation[name]=digest(OUT/name)
    registry_path=ROOT/"V3A_EXPERIMENT_REGISTRY.json"
    registry=read_json(registry_path)
    registry["final_system"] = dict(status="FROZEN_TARGET_FREE_READY",run=path,config_sha256=digest(CONFIG),
        bundle_sha256=digest(OUT/"bundle/bundle.json"),results_sha256=digest(output),profile_sha256=digest(OUT/"profile.json"),
        independent_protocol_sha256=bundle["protocol_sha256"],replayed_case_folds=len(measured),
        implementation_sha256=implementation,history_sha256=digest(ROOT/"AIRQ_ASTRA_PROJECT_HISTORY.md"),
        independent_evaluation="NOT RUN",development_2024_access=False,final_access=False,neural_training=False)
    if rebuild:
        registry["final_system"]["reproducibility_sha256"]=digest(rebuild_file)
    atomic(registry_path,json.dumps(registry,indent=2)+"\n")
    verify_seals(protected)
    print(f"Frozen report and {len(records)} consolidated rows written",flush=True)


if __name__=="__main__":
    main()
