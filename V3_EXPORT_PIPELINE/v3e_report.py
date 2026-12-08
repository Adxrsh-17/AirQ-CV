"""Publish measured V3E results and the independent-confirmation decision."""

from collections import Counter
import json
import shutil

from .contract import ROOT, digest, read_json
from .v3a_dataset import atomic, csv_write
from .v3a_multiyear_baselines import csv_rows
from .v3a_residual import verify_seals
from .v3c_report import pct, table
from .v3e_source import CONFIG, OUT


def publish(name, text):
    for folder in (ROOT,OUT):
        atomic(folder/name,text.rstrip()+"\n")


def effect(row, simultaneous=False):
    lo,hi = ("simultaneous_lo","simultaneous_hi") if simultaneous else ("ci_lo","ci_hi")
    return f"{pct(row['skill'])} ({pct(row.get(lo))}, {pct(row.get(hi))})"


def choose(rows, config):
    eligible = []
    for arm in config["arms"]:
        scores = []
        for fold in config["folds"]:
            group = [r for r in rows if r["method"]==arm and r["fold"]==fold]
            headline = [r for r in group if r["stratum"]=="all"]
            stress = [r for r in group if r["stratum"]=="missing_stress"]
            seasons = [r for r in group if r["stratum"] not in ("all","missing_stress")]
            if ({r["reference"] for r in headline}!=set(config["references"]) or
                    any(not r["simultaneous_lo"] or float(r["simultaneous_lo"])<=0 for r in headline) or
                    len(stress)!=1 or float(stress[0]["skill"])<=0 or sum(float(r["skill"])>0 for r in seasons)<3):
                continue
            scores.append(float(next(r for r in headline if r["reference"]=="V3D")["skill"]))
        if len(scores)==2:
            eligible.append((min(scores),arm))
    return max(eligible)[1] if eligible else None


def main():
    config = read_json(CONFIG)
    receipt = read_json(OUT/"run_receipt.json")
    plan = read_json(OUT/"plan.json")
    acquisition = read_json(OUT/"acquisition.json")
    pilot = read_json(OUT/"pilot.json")
    metrics = OUT/"metrics.csv"
    if (digest(CONFIG)!=receipt["config_sha256"] or digest(metrics)!=receipt["metrics_sha256"] or
            digest(OUT/"acquisition.json")!=receipt["acquisition_sha256"] or digest(OUT/"pilot.json")!=acquisition["pilot_sha256"]):
        raise ValueError("Experiment receipts changed")
    verify_seals({ROOT/p:h for p,h in plan["inputs"].items()})
    source = acquisition["rows"]
    physical = read_json(OUT/"physical_support.json")
    diagnostics = read_json(OUT/"diagnostics.json")
    all_rows = csv_rows(metrics)
    rows = [r for r in all_rows if r["status"]=="MEASURED"]
    candidate = choose(rows,config)
    decision = "NOMINATE_INDEPENDENT_CONFIRMATION" if candidate else "NO_PROMOTION_STOP_GFS_TUNING"
    path = OUT.relative_to(ROOT).as_posix()
    support = table(("Fold","Full fields fit / validation","Evaluated input scope","Evaluated fit","Evaluated validation / locked"),
                    [(r["fold"],f"{r['full_atmospheric_support']['fit']} / {r['full_atmospheric_support']['validation']}",
                      r["scope"],r["fit_weather_origins"],f"{r['test_weather_origins']} / {r['test_total_origins']}")
                     for r in diagnostics])
    annual = table(("Arm","Reference","2022 MSE skill and adjusted 95% band","2023 MSE skill and adjusted 95% band"),[
        (arm,ref,*[next((effect(r,True) for r in rows if r["stratum"]=="all" and r["method"]==arm and
                        r["reference"]==ref and r["fold"]==fold),"—") for fold in config["folds"]])
        for arm in config["arms"] for ref in config["references"]])
    season_rows = [r for r in rows if r["reference"]=="V3D" and r["stratum"] not in ("all","missing_stress")]
    season_table = table(("Fold","Arm","Positive seasons","Lowest seasonal skill","Highest seasonal skill","Missingness stress"),[
        (fold,arm,sum(float(r["skill"])>0 for r in selected),
         pct(min(float(r["skill"]) for r in selected)),pct(max(float(r["skill"]) for r in selected)),
         next(effect(r) for r in rows if (r["fold"],r["method"],r["stratum"])==(fold,arm,"missing_stress")))
        for fold in config["folds"] for arm in config["arms"]
        if (selected:=[r for r in season_rows if (r["fold"],r["method"])==(fold,arm)])])
    if not season_rows:
        season_table = "**Unrun.** The source support gate did not permit a fit."
    states = Counter(r["status"] for r in source)
    rain_states = Counter(r.get("rain_status","UNRUN") for r in source)
    timed = Counter(str(a["status"]) for r in source for a in r["attempts"])
    parity = [p for r in pilot["rows"] for p in r["parity"].values()]
    compared = sum(len(p["max_abs_differences"]) for p in parity)
    direct_pilot = sum(not p["max_abs_differences"] for p in parity)
    pilot_s = pilot["seconds"]
    initial_path = OUT/"pilot_initial.json"
    if initial_path.exists():
        pilot_s += read_json(initial_path)["seconds"]
    retained = sum(p.stat().st_size for folder in ("ncss","rain_nodd") for p in (OUT/folder).glob("*")
                   if p.suffix in (".nc",".npz"))
    meta_bytes = sum(r.get("delivery",{}).get("bytes",0) for r in source)
    indexed_fields = [x for row in source for stage in ("direct_primary","direct_recovery","rain_attempts")
                      for x in row.get(stage,{}).values() if x["status"]=="COMPLETE"]
    transport = acquisition.get("repair",{})
    transition_path = OUT/"transport_transition.json"
    transition = read_json(transition_path)["previously_elapsed_s"] if transition_path.exists() else 0
    rain_transition = OUT/"rain_transition.json"
    pending = read_json(rain_transition)["previously_elapsed_s"] if rain_transition.exists() else 0
    panel_seconds = acquisition["seconds"]+transport.get("seconds",0)+transition+pending
    indexed_receipt = OUT/"transport_repair_budget.json"
    indexed_used = read_json(indexed_receipt)["reserved_bytes"] if indexed_receipt.exists() else 0
    reserved = indexed_used+acquisition.get("rain_reserved_bytes",0)
    transport_reference = (f"Indexed NOAA reads supplied {len(indexed_fields)} additional lead files with "
                           f"{sum(p['bytes'] for p in indexed_fields)/1048576:.2f} MiB of successful range and index payload. "
                           f"Reserved indexed capacity was {reserved/1048576:.2f} MiB. "
                           f"[Transport-only amendment]({path}/transport_repair_config.json)")
    contingency = receipt["rain_contingency_used"]
    contingency_note = (f"The regional mirror repeatedly returned HTTP 503 or timed out. The resumed receipt writer also hit "
                        f"a Windows file replacement conflict. Recovery reused committed subsets and retrieved just the missing "
                        f"original cumulative rainfall fields. Rain availability was {dict(rain_states)}. The already declared "
                        f"two-half rain arm ran by itself. Ventilation, 850 hPa transport and both joint arms were unrun due to "
                        f"insufficient full-field coverage. No validation scores informed this change. "
                        f"[Coverage contingency]({path}/rain_contingency_config.json)" if contingency else "")
    max_rain_difference = max((p["max_abs_differences"][0] for p in parity if p["max_abs_differences"]),default=0)
    selected_support = [r for r in physical if r["scope"]==("rain_contingency" if contingency else "full_atmospheric")]
    rejected = sum(r["status"]!="MEASURED" for r in selected_support)
    clipped = sum(r.get("packing_negative_cells",0) for r in selected_support)
    underground = sum(r.get("underground_cells",0) for r in physical if r["scope"]=="full_atmospheric")
    publish("V3E_ATMOSPHERIC_ANALYSIS.md",f"""# V3E SO₂ atmospheric predictors

**{decision}.** {len(rows)} measured comparisons on the reused 2022 and 2023 five-day folds. These results are exploratory. Simultaneous bands address the V3E comparison family. They do not undo prior adaptation to the same years.

## Source verification and resource use

Reused the prior-day 12 UTC GFS forecast cycles and 10 m wind from V3D. The three new 0.25° regional files per eligible cycle supply cumulative precipitation at model hours 12, 72 and 132. The middle file adds boundary-layer height, 850 hPa wind and surface pressure. Subtracting consecutive cumulative fields measures exactly two contiguous 60-hour rainfall intervals across the five-day target. Time bounds, parameter identities, latitude–longitude centers and physical units were checked. Values between the two halves do not resolve subdaily event timing. No target-period observed weather entered the fit. [NOAA GFS description](https://www.emc.ncep.noaa.gov/emc/pages/numerical_forecast_systems/gfs.php) · [NCAR forecast archive](https://gdex.ucar.edu/datasets/d084001/) · [NetCDF interval handling](https://docs.unidata.ucar.edu/tds/5.6/adminguide/ncss_grid.html)

The regional snapshots were linked to contemporaneous NOAA NODD objects using the V3D single-part ETag and 30-minute timing margin. The bounded sample compared {compared} region-wide fields directly against exact NOAA messages. Maximum rain disagreement was {max_rain_difference:.3g} kg/m². {direct_pilot} pilot lead files used original indexed messages after the mirror timed out. As in V3D, time evidence concerns the archive object. Historical deployment receipt records remain unavailable. [NOAA public archive](https://registry.opendata.aws/noaa-gfs-bdp-pds/) · [S3 object metadata](https://docs.aws.amazon.com/AmazonS3/latest/userguide/UsingMetadata.html) · [Source pilot]({path}/pilot.json)

Full-field source issue outcomes were {dict(states)}. Usable full-field issues numbered {receipt['atmosphere_issues']}. Usable rain-only issues numbered {receipt['rain_supported_issues']}. The evaluated scope rejected {rejected} issues for nonmonotone cumulative rain. It set {clipped} negative rain differences within the 0.05 kg/m² packing tolerance to zero. The full-field 850 hPa gate masked {underground} regional cell-issue values below terrain. Gas masks stayed fixed. Panel acquisition and repairs took {panel_seconds:.1f} s, the bounded pilot including its first attempt took {pilot_s:.1f} s, and CPU fitting and archive verification took {receipt['seconds']:.1f} s. The regional cache accounts for {retained/1048576:.2f} MiB, NOAA source listings for {meta_bytes/1048576:.2f} MiB, and indexed pilot messages for {sum(p['bytes'] for p in parity)/1048576:.2f} MiB. Recorded regional request outcomes were {dict(timed)}. Totals exclude HTTP headers and incomplete payloads. [Source ledger]({path}/acquisition.json) · [Physical support]({path}/physical_support.json)

{transport_reference}

{contingency_note}

{support}

## Hypotheses and matched forecasting

Mixing depth times 10 m wind speed measures midpoint ventilation. The 850 hPa vector tests whether resolved transport aloft adds information over V3D surface winds. The rain halves represent sustained wet conditions early and late in the target window. The joint constrained arm limits incremental rain coefficients to nonpositive values conditional on the other inputs. All other coefficients are unconstrained. These proxies omit emissions, plume injection height, chemistry, vertical sensitivity and cloud-dependent retrieval selection. Indian TROPOMI SO₂ research documents chemical loss, transport and cloud-dependent observability. [Indian SO₂ study](https://acp.copernicus.org/articles/25/1851/2025/)

The model adds centered, fixed-penalty SO₂ residual corrections to the replayed V3D predictor. Fit statistics use common pre-cutoff released labels. Forecasts with missing new fields fall back to V3D. B2, B3 and V3D use the same signed gas data, native target mask and issues. MSE skill is one minus the error ratio. Simultaneous bounds use 399 paired three-origin blocks retaining whole spatial maps, a per-fold max standardized deviation over all comparisons and a 2.5% per-fold error budget. Rain-only scoring further divides the budget across the five originally planned arms. Season and missingness checks are descriptive. Seasonal spans with fewer than four blocks have no interval.

{annual}

## Seasonal robustness and missingness

Seasonal skill uses V3D as the comparator. The missingness stress withholds new predictors on every fifth complete validation issue, preserving all target cells and falling back to V3D.

{season_table}

Fitting and validation means, slopes and V3D replay RMSE are preserved with the checks. V3D NO₂ skill versus B2 changed sign across years, and the extended CO weather fit lost substantially to B0 in both years. V3E therefore restricted fitting to SO₂. Neural training, longer leads, 2024 and final evaluation were unrun. [Diagnostics]({path}/diagnostics.json) · [Test log]({path}/tests_final.log)

## Alternative source and evidentiary threshold

The CAMS global atmospheric composition forecast archive documents SO₂ total column in kg/m² on a 0.4° product grid. It includes chemistry and operational forecast initialization information unavailable to the GFS-only probes. The research archive has a delivery delay, and historical operational SO₂ object availability for these issues remains unverified. A prior-day 12 UTC CAMS five-day forecast would cover only the first 108 hours of the target. One bounded regional, immutable-vintage sample is worth testing if historical operational lineage or prospective receipts can be established. A fair test must convert column units, preserve the exact signed target and mask, and evaluate the documented forecast support with training-only calibration. Previous India-wide work observed a substantial CAMS column bias. CAMS acquisition and scoring were unrun. [CAMS parameter and archive](https://ads.atmosphere.copernicus.eu/datasets/cams-global-atmospheric-composition-forecasts?tab=overview) · [CAMS operational documentation](https://confluence.ecmwf.int/pages/viewpage.action?pageId=503513185) · [India comparison](https://acp.copernicus.org/articles/25/1851/2025/)

## Reproduction

Run `python -m V3_EXPORT_PIPELINE.v3e_source pilot`, then `python -m V3_EXPORT_PIPELINE.v3e_source acquire --prefer-indexed`, and `python -m V3_EXPORT_PIPELINE.v3e_source repair` for the full panel. For the measured mirror failure, resume the locked issue schedule with `python -m V3_EXPORT_PIPELINE.v3e_rain_source` using the saved source receipts. Then run `python -m V3_EXPORT_PIPELINE.v3e_atmospheric` and `python -m V3_EXPORT_PIPELINE.v3e_report`. The scoped reader verified {receipt['archive_rows']} pre-2024 archive rows and {receipt['predecessor_seals']} predecessor seals. [Frozen config](V3E_EXPERIMENT_CONFIG.json) · [Run receipt]({path}/run_receipt.json)
""")
    outcome = (f"Nominate `{candidate}` for a genuinely new evaluation. Keep the frozen research configuration pending independent confirmation."
               if candidate else "Stop incremental GFS tuning. For five-day forecasting, retain B2 for NO₂, B0 for CO and B3 for SO₂. Retain V3D SO₂ as an unpromoted comparator.")
    publish("V3E_RESEARCH_DECISION.md",f"""# V3E research decision

**{decision}.** {outcome} The same two reused validation folds supply all measured V3E evidence.

The only next development step with a distinct information source is a bounded CAMS SO₂ column provenance and coverage audit, or prospective collection of immutable composition forecast objects if historical receipts are unavailable. A new independent evaluation and the existing frozen references should determine whether further modeling is justified.

[Analysis](V3E_ATMOSPHERIC_ANALYSIS.md) · [Results](V3E_EXPERIMENT_RESULTS.csv)
""")
    for label in ("NO2","CO","CAMS","neural_training","longer_weather_leads","final_evaluation"):
        all_rows.append(dict(status="NOT RUN",method=label,stratum="unrun"))
    out_csv = ROOT/"V3E_EXPERIMENT_RESULTS.csv"
    csv_write(out_csv,all_rows,list(dict.fromkeys(k for row in all_rows for k in row)))
    shutil.copyfile(out_csv,OUT/out_csv.name)
    registry = ROOT/"V3A_EXPERIMENT_REGISTRY.json"
    index = read_json(registry)
    index["v3e_atmospheric"] = dict(status="MEASURED" if rows else "NOT_RUN_COVERAGE",decision=decision,candidate=candidate,
              report=path,config_sha256=digest(CONFIG),results_sha256=digest(out_csv),acquisition_sha256=receipt["acquisition_sha256"],
              measured_rows=len(rows),full_weather_issues=receipt["atmosphere_issues"],
              rain_supported_issues=receipt["rain_supported_issues"],rain_contingency_used=contingency,adaptive_validation=True,
              development_2024_access=False,final_access=False,neural_training=False)
    atomic(registry,json.dumps(index,indent=2)+"\n")
    for name in ("v3e_source.py","v3e_rain_source.py","v3e_atmospheric.py","v3e_report.py"):
        shutil.copyfile(ROOT/"V3_EXPORT_PIPELINE"/name,OUT/name)
    print(f"{decision}: {len(rows)} measured comparisons",flush=True)


if __name__=="__main__":
    main()
