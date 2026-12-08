"""Publish the measured V3F source gate and the unrun forecast matrix."""

import json
from math import ceil, prod
import shutil

from pyproj import Transformer

from .contract import ROOT, digest, read_json
from .v3a_dataset import atomic, csv_write
from .v3a_residual import verify_seals
from .v3c_report import table
from .v3f_cams import CONFIG, OUT


def emit(name,content):
    for folder in (ROOT,OUT):
        atomic(folder/name,content.rstrip()+"\n")


def planning_estimate(config,validation):
    grid = read_json(ROOT/"V3A_DATASET_VERSION.json")["grid"]
    dx,rx,x,ry,dy,y = grid["transform"]
    if rx or ry or dx<=0 or dy>=0:
        raise ValueError("Unexpected rotation or grid orientation")
    box = (x,y+dy*grid["height"],x+dx*grid["width"],y)
    west,south,east,north = Transformer.from_crs(grid["crs"],"EPSG:4326",always_xy=True).transform_bounds(*box)
    shape = (ceil((north-south)/.4)+2,ceil((east-west)/.4)+2)
    minimum_panel = validation+config["minimum_fit_origins_if_feasible"]
    return shape,minimum_panel,minimum_panel*121*prod(shape)*4/1048576


def main():
    config = read_json(CONFIG)
    plan = read_json(OUT/"input_seal.json")
    receipt = read_json(OUT/"receipt.json")
    if (digest(CONFIG)!=receipt["config_sha256"] or digest(OUT/"input_seal.json")!=receipt["input_sha256"] or
            digest(OUT/"coverage.json")!=receipt["coverage_sha256"] or digest(OUT/"costing.json")!=receipt["costing_sha256"]):
        raise ValueError("V3F artifact seal differs")
    for key,info in receipt["ads"].items():
        if digest(OUT/f"ads_{key}.json")!=info["sha256"]:
            raise ValueError("Official catalogue snapshot changed")
    verify_seals({ROOT/p:h for p,h in plan["inputs"].items()})
    if receipt["status"]!="STOPPED_NO_CAUSAL_FULL_WINDOW":
        raise ValueError("Gate requires further delivery investigation before this report applies")
    observed = read_json(OUT/"coverage.json")
    costing = read_json(OUT/"costing.json")
    folds = observed["folds"]
    path = OUT.relative_to(ROOT).as_posix()
    all_rows = [row for values in folds.values() for row in values]
    if any(q["scheduled_full_window"] or not q["best"] for q in all_rows):
        raise ValueError("The reported gate disagrees with the issue inventory")
    shape,panel,est = planning_estimate(config,len(all_rows))
    missing = sorted({r["uncovered_hours"] for r in all_rows})
    nbytes = (sum(r["bytes"] for r in receipt["ads"].values())+sum(r["bytes"] for r in costing.values())+
              receipt.get("initial_costing_bytes",0))
    collection = read_json(OUT/"ads_collection.json")
    archive_start = collection["extent"]["temporal"]["interval"][0][0][:10]

    summary = table(("Fold","Locked issues","Complete at issue","Forecast hours covered","Hours missing",
                     "Sealed valid target cells"),
                    [(k,len(values),sum(q["scheduled_full_window"] for q in values),
                      ", ".join(map(str,sorted({q["covered_hours"] for q in values}))),
                      ", ".join(map(str,sorted({q["uncovered_hours"] for q in values}))),
                      f"{plan['cohorts'][k]['valid_target_cells']:,}") for k,values in folds.items()])
    sample = table(("Pilot issue UTC","Prior available cycle UTC","Advertised terminal lead",
                    "Required terminal lead","Continuous hours available under schedule"),
                   [(r["issue"][:10],r["best"]["cycle"][:16],r["best"]["catalog_max_lead"],
                     r["best"]["required_end_lead"],r["covered_hours"]) for r in observed["pilot"]])
    audit = f"""# V3F CAMS SO₂ feasibility

**STOPPED_NO_CAUSAL_FULL_WINDOW.** The live ADS catalogue had zero complete five-day schedule-eligible SO₂ forecast vintages across {len(all_rows)} locked issues. The pilot measured lead availability, request eligibility and metadata transfer. Forecast skill and calibration were unrun.

## Product and target

The audited ADS collection is the operational CAMS global atmospheric composition **forecast** archive, with catalogue coverage beginning {archive_start}. The regional request fixed `type=forecast`, `total_column_sulphur_dioxide` and the actual initialization UTC. ECMWF identifies the field as `tcso2`, GRIB parameter 210126, in kg/m². The 0.4° ADS grid interpolates CAMS's roughly 40 km model output. Other fields include column NO₂ and CO and model-level mixing ratios. The feasibility pilot requested metadata for SO₂ alone. [ADS collection](https://ads.atmosphere.copernicus.eu/datasets/cams-global-atmospheric-composition-forecasts?tab=overview) · [ECMWF product specification](https://confluence.ecmwf.int/pages/viewpage.action?pageId=473853131)

The locked S5P observation is `COPERNICUS/S5P/OFFL/L3_SO2` band `SO2_column_number_density` in mol/m². The signed, orbit-averaged retrieval uses finite source observations on the project’s 5 km equal-area target grid. Dividing CAMS SO₂ mass column by the NIST molar mass of {config['mol_mass_kg_per_mol']:.6f} kg/mol gives mol/m². Unit compatibility leaves differences in vertical sensitivity, retrieval support, grid footprint and overpass sampling. A model column is a predictor for this observable. It cannot substitute for a satellite retrieval, and no spatial alignment or numerical parity claim was made without a raster. [S5P band and retrieval metadata](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S5P_OFFL_L3_SO2) · [NIST molecular mass](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7446095) · [Local data contract](V3_DATASET_CONTRACT.md)

CAMS initializes forecasts with an operational 4D-Var analysis and then evolves chemistry, transport and emissions. Its initial state can contain upstream satellite information, so any incremental skill would be independent of the compared *predictor bundle* only in the conditional statistical sense. It would not prove observational independence. The dated 48r1-era ECMWF documentation lists TROPOMI SO₂ among monitored observations. Per-cycle SO₂ assimilation provenance was unavailable. EAC4 reanalysis and target-time analyses were outside the candidate scope. The audited years span 47r2 in the 2021 pilot, 47r3 in 2022 and early 2023, and 48r1 by the August 2023 pilot. Documented transitions include the 2022 47r3 operational updates, VIIRS aerosol assimilation in February 2023 and the June 2023 composition, meteorology and GRIB upgrade. [Dated ECMWF cycle and assimilation documentation](https://confluence.ecmwf.int/pages/viewpage.action?pageId=473853131) · [48r1 implementation](https://confluence.ecmwf.int/spaces/COPSRV/pages/315580957/Implementation+of+IFS+cycle+48r1+for+CAMS)

## Causal lead gate

The protocol fixes each issue at 00 UTC and its validation target to `[issue, issue + 120 h)`. The preceding 12 UTC cycle is nominally disseminated by 22 UTC. Its 120-hour forecast reaches issue +108 h. Reaching the target boundary requires a 132-hour forecast. The same-date 00 UTC cycle reaches the target boundary but its scheduled delivery is 10 UTC, after issuance. Earlier cycles end sooner. Neither later releases nor retrospective analyses can fill the issue-time gap. Nominal release times describe ECMWF operational dissemination. The public ADS archive is delayed and the audited metadata supply no immutable historical delivery receipt. Even granting all previous-day cycles on-time delivery, their advertised leads fail the full-window gate. [ECMWF operational availability](https://confluence.ecmwf.int/pages/viewpage.action?pageId=473853131) · [CAMS archive delay](https://confluence.ecmwf.int/pages/viewpage.action?pageId=621025954)

{summary}

{sample}

The three-pilot and two-fold results came from the live official date-, variable-, product- and cycle-specific request constraints. The bounded public costing request specified one SO₂ GRIB field in a 0.4° × 0.4° Tamil Nadu box for the preceding 12 UTC cycle. Lead 120 returned cost {costing['advertised']['reply']['cost']:.0f} with no rejection flag. Lead 132 returned `request_is_valid={str(costing['required']['reply']['request_is_valid']).lower()}` even though the HTTP status was {costing['required']['status']}. The costing API did not enqueue data retrieval. [Catalogue and audit evidence]({path}/coverage.json) · [Exact requests and costing replies]({path}/costing.json)

## Scope, costs and unrun experiments

The pilot transferred {nbytes/1024:.1f} KiB of metadata and used {receipt['seconds']:.1f} s, including the costing replay that preserved the response bodies. It downloaded {receipt['grid_payloads_downloaded']} raster payloads and ran {receipt['fit_jobs']} fitting jobs. An illustrative fully covered panel with {panel} issues, 121 hourly boundary samples and a padded {shape[0]} × {shape[1]} CAMS grid would require about {est:.1f} MiB of float32 SO₂ values before packaging. That estimate excludes archive latency, tape staging, headers and any auxiliary fields. It is a planning estimate.

Raw CAMS, train-only affine CAMS, B3 plus a CAMS anomaly, and V3D plus a CAMS anomaly were all unrun. B2, B3 and V3D stay frozen. No MAE, RMSE, MSE skill, paired intervals or seasonal effects were estimated for CAMS. The verified issue and mask fingerprints refer to the existing benchmark only. The gate used no target arrays and neither 2024 nor final evaluation data entered the task. [Prespecified arms and selection](V3F_EXPERIMENT_CONFIG.json) · [Sealed cohorts]({path}/input_seal.json) · [Run receipt]({path}/receipt.json) · [Test log]({path}/tests.log)

## Alternatives and independent confirmation

NASA’s historical GEOS-CF v1 is a genuinely different composition model at 0.25°. Its documented daily 12 UTC initialization and five-day integration give the same nominal 108 hours at a midnight issue. Its near-surface SO₂ fields would also need an appropriate column product or independently validated vertical integration. A documented 120-hour integration cannot fill the current full-window gap. NASA data acquisition and scoring were unrun. [NASA GEOS-CF schedule and properties](https://gmao.gsfc.nasa.gov/gmao-products/geos-cf/faq_geos-cf/) · [Historical GEOS-CF v1 product description](https://ntrs.nasa.gov/api/citations/20220008789/downloads/tempo_knowland_1jun22_poster.pdf?attachment=true)

Keep the existing five-day system. A substantially different feasible direction would require a demonstrably issue-available composition forecast with adequate horizon, or new release-stamped emission information that changes the predictors. The metadata review found no eligible composition alternative. A shorter or overpass-only target is a different question and would require a new protocol and evidence of exact observation support.

If eligible forecasts become available, freeze the operator, one candidate, a pre-cutoff training sample and the B3/V3D comparators before accessing an explicitly authorized, previously unseen year with at least 72 consecutive target windows. Log the original source object, forecast initialization, lead bounds, release receipt and masks at issue time. Use the same signed target and whole-map 15-day paired blocks, with simultaneous lower bounds above zero against both controls and predeclared seasonal reporting. This protocol was specified without opening confirmation targets. Prior 2022–2023 inspection prevents independent-confirmation claims on those folds.

## Reproduction

Run `python -m V3_EXPORT_PIPELINE.v3f_cams` and then `python -m V3_EXPORT_PIPELINE.v3f_report` in the workspace virtual environment. The source program is a bounded catalogue and costing audit. It verified {receipt['predecessor_seals']} predecessor seals and the saved V3D issue identifiers with zero target payload reads.
"""
    emit("V3F_CAMS_ANALYSIS.md",audit)
    emit("V3F_RESEARCH_DECISION.md",f"""# V3F research decision

**FREEZE_FIVE_DAY_SYSTEM.** All {len(all_rows)} locked forecast issues were short by {", ".join(map(str,missing))} hours in the latest schedule-eligible CAMS cycle. The full-window gate failed before any field download or scoring. The alternative GEOS-CF schedule also lacks full five-day nominal coverage.

For the five-day target, retain B2 for NO₂, B0 for CO and B3 for SO₂. Keep V3D SO₂ as an exploratory comparator. Resume composition work only when new source evidence supports the complete interval and preserves historical issue-time availability. Independent confirmation remains unrun. GFS tuning, neural training, 2024 and final evaluation remained outside this task.

[Feasibility analysis](V3F_CAMS_ANALYSIS.md) · [Measured and unrun rows](V3F_EXPERIMENT_RESULTS.csv)
""")
    rows = [dict(stage="pilot_coverage",status="MEASURED",product="SO2",issue=r["issue"],
                 covered_hours=r["covered_hours"],missing_hours=r["uncovered_hours"],full_window=r["scheduled_full_window"])
            for r in observed["pilot"]]
    for fold,values in folds.items():
        for r in values:
            rows.append(dict(stage="fold_coverage",status="MEASURED",product="SO2",fold=fold,issue=r["issue"],
                             covered_hours=r["covered_hours"],missing_hours=r["uncovered_hours"],full_window=r["scheduled_full_window"]))
        for arm in config["conditional_arms"]:
            for reference in config["conditional_references"]:
                rows.append(dict(stage="forecast_scoring",status="NOT_RUN_COVERAGE",product="SO2",fold=fold,
                                 method=arm,reference=reference,reason=receipt["status"]))
    for label,probe in costing.items():
        rows.append(dict(stage="costing",status="MEASURED",product="SO2",method=label,lead_hours=probe["lead"],
                         http_status=probe["status"],reason=probe["reply"].get("request_is_valid","NO_REJECTION_FLAG")))
    for mode in ("CAMS_grid_pilot","GEOS_CF_scoring","independent_confirmation","neural_training","GFS_tuning"):
        rows.append(dict(stage="unrun",status="NOT RUN",product="SO2",method=mode,reason=receipt["status"]))
    result = ROOT/"V3F_EXPERIMENT_RESULTS.csv"
    csv_write(result,rows,list(dict.fromkeys(k for row in rows for k in row)))
    shutil.copyfile(result,OUT/result.name)
    registry = ROOT/"V3A_EXPERIMENT_REGISTRY.json"
    current = read_json(registry)
    current["v3f_cams"] = dict(status=receipt["status"],decision="FREEZE_FIVE_DAY_SYSTEM",
                              run=path,config_sha256=digest(CONFIG),results_sha256=digest(result),
                              coverage_sha256=receipt["coverage_sha256"],audited_origins=len(all_rows),
                              complete_origins=0,measured_forecast_rows=0,
                              development_2024_access=False,final_access=False,neural_training=False)
    atomic(registry,json.dumps(current,indent=2)+"\n")
    for name in ("v3f_cams.py","v3f_report.py"):
        shutil.copyfile(ROOT/"V3_EXPORT_PIPELINE"/name,OUT/name)
    print(f"{len(all_rows)} matched issue IDs and no full-window CAMS vintages. FREEZE_FIVE_DAY_SYSTEM.",flush=True)


if __name__=="__main__":
    main()
