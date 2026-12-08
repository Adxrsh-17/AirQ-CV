# AirQ-Astra project history and research handoff

Updated 1 December 2026, India Standard Time.

## Current status

AirQ-Astra forecasts five-day satellite-observed atmospheric columns over Tamil Nadu. It covers tropospheric NO₂, vertically integrated CO, and SO₂ at forecast horizons of 5, 10, 15, 30, 60, and 120 days. The verified V3A archive contains **438 consecutive five-day intervals and 1,752 verified product rows**. We evaluated five statistical methods across three chronological validation years and published **270 measured comparisons**.

The frozen final system uses **B2 damped persistence at 5, 10 and 15 days for NO₂**, **B3 Ridge at five days for SO₂**, and **B0 seasonal climatology for every other case**. All 36 selected 2022–2023 case-fold scores were reproduced. The final numerical bundle was refitted on permitted data with labels released by 2024-01-01. It has passed target-free execution and fallback tests.

The V4.10 single-analyst supplementary retrospective evaluation is complete. All six distinct-method comparisons met the non-inferiority margin, and 11 cases showed deterministic same-method equality. No case established superiority. The empirical interval criterion failed for CO at 5 and 120 days. The original retrospective positive-support rule remains failed, and prospective operational confirmation is unrun. [Supplementary evaluation report](C:/Users/antor/AppData/Local/AirQAstra/SingleAnalystRetrospective-20261130/experiments/AIRQ_ASTRA_MISSINGNESS_SUPPLEMENT_20261130/evaluation/AIRQ_ASTRA_RETROSPECTIVE_FINAL_REPORT.md)

The target is a satellite column in mol m⁻² over a 5 km analysis cell. Operational forecast claims would require historical publication and input-vintage evidence. Estimating surface concentrations or AQI would require a separate target, ground observations, and a separate verification protocol. The 2024 benchmark is development evidence, and a blind final evaluation remains outside this history.

Start future work with the frozen model, configuration and independent protocol. Use the registry to trace earlier research, and open more history only when needed. [Final model](AIRQ_ASTRA_FINAL_MODEL.md) · [Frozen config](AIRQ_ASTRA_FINAL_CONFIG.json) · [Independent protocol](AIRQ_ASTRA_INDEPENDENT_EVALUATION_PROTOCOL.md) · [Consolidated evidence](AIRQ_ASTRA_CONSOLIDATED_RESULTS.csv) · [Registry](V3A_EXPERIMENT_REGISTRY.json)

The corrected academic submission is sealed. The objective audit records partial success and preserves each evaluation scope. The submission includes the frozen CPU inference fixture, aggregate results, scientific audit, viva preparation and reproducibility commands. [Submission README][submission-readme] · [Submission ZIP][submission-zip] · [Predecessor research report][research-report]

The final scientific audit found that the predecessor's master index omitted 90 frozen `development_2024` rows. The corrected submission restores all 90 from the authoritative source. Its master index now has 14,690 unique source records and 270 V3A benchmark rows, with 90 per fold. Timing, uncertainty and historical labels were corrected, and the archived V4.10 evidence and frozen inference remain byte-identical. [Source benchmark](V3A_BASELINE_RESULTS_MULTYEAR.csv) · [Original scientific audit][scientific-audit] · [Corrected closure][submission-closure]

## Workspace and important paths

~~~text
C:\Users\antor\OneDrive\Desktop\7th sem\Final_year\AirQ_Astra_Workspace
~~~

The paths below are relative to this root. Run PowerShell commands from the root. The active local environment is .venv\Scripts\python.exe. The authorized Earth Engine project used for V3 is psychedelic-scene-453319-g3.

| Path | What to find there |
|---|---|
| [docs](docs/) and [decision records](docs/adr/) | Project scope, scientific contract, leakage prevention, evaluation, and dated design decisions |
| [data/raw](data/raw/) | Original Chennai-area archive and accompanying legacy manifest |
| [data/raw_full438](data/raw_full438/) | Legacy statewide TIFFs and five-day schedule used by the V1/V2 cache |
| [data/processed](data/processed/) | Derived legacy features, aligned optical tensors and model caches |
| [AirQ_CV_Optimization](AirQ_CV_Optimization/) | Historical DC-Net and Dual Clock material plus the separate Fresh V1 and archived V2 experiments |
| [Fresh V1 code](AirQ_CV_Optimization/fresh_forecast/) and [V1 run](AirQ_CV_Optimization/experiments/V1_FULL_S42_20261123/run/) | Data reader, architecture and training code, exact runtime config, manifests, fit state and checkpoints |
| [Archived V2 code](AirQ_CV_Optimization/archived_v2/) and [V2 archive](AirQ_CV_Optimization/experiments/V2_ARCHIVE_20261123/) | Chronological folds, configuration lock, paired comparisons, diagnostics and experiment receipts |
| [V3_EXPORT_PIPELINE](V3_EXPORT_PIPELINE/) | Earth Engine exporter, exact grid, scientific checks, incremental V3A reconstruction and baseline code |
| [Original verified V3 pilot](experiments/V3_PILOT_20261124_live5/) | Gas and weather payloads, sealed plan, source snapshot and masked domain |
| [s2_earthsearch](s2_earthsearch/) | Sentinel-2 discovery, bounded asset reads, grid alignment, native processing, caching and tests |
| [V3A 2023 pilot](experiments/V3A_CONTIGUOUS_2023_20261124/) | 288 verified rows, signed unscaled dataset, pilot metrics, configs and tests |
| [V3A multiyear run](experiments/V3A_MULTIYEAR_20261125/) | Immutable plan, batch and attempt ledgers, per-row gas/weather payloads, verification outputs and fold artifacts |
| [Multiyear dataset manifest](V3A_MULTYEAR_DATASET_MANIFEST.csv) | One row per product and interval, with source record, array digest, masks/count summaries and reuse information |
| [Dataset version](V3A_DATASET_VERSION.json) and [evaluation protocol](V3A_EVALUATION_PROTOCOL.json) | Dataset and manifest hashes, grid and date bounds, forecast issue policy, evaluation cutoffs and statistical controls |
| [Fold result directories](experiments/V3A_MULTIYEAR_20261125/evaluation/) | Main fold metrics, spatial and temporal diagnostics, CO feature gain, fit gaps, ablations, and completion receipts |
| [Final system package](experiments/AIRQ_ASTRA_FINAL_SYSTEM_20261126/) | Numeric bundle, permitted benchmark replays, empirical uncertainty transfer, target-free profile, test logs and synthetic smoke fixture |

For the verified data, start with the multiyear manifest. Its record paths point to the experiment directories holding the actual payloads, including independently reused rows. A product directory holds arrays.npz and record.json. The record carries source IDs, collection, band names, timestamps, physical units, raster metadata and checksums. Keep those sidecars with the arrays when moving or reproducing an experiment.

## Dataset inventory and acquisition

| Data family | How it was obtained | Main use and caveat |
|---|---|---|
| Legacy Sentinel-5P numeric tiers | Existing Earth Engine composite TIFF exports. Git recovery found the historical statewide exporter at commit 347fc7b in s2_s5p_data_collection_Multi_orbital_tracks_for_fullTN_.ipynb. Filename, geometry and fixture evidence match the archive. | The statewide manifest binds 438 gas TIFFs used in V1/V2. Read the three channels as raw_band_1, raw_band_2 and raw_band_3 for scientific reporting. The historical notebook uses medians and includes a fill-and-floor step, which can conflate missing observations, negative retrievals and true zeros. Per-file physical identities, signed support and retrieval provenance were never recovered. |
| Legacy Sentinel-2 composites | Existing Earth Engine composite TIFFs with a recovered candidate band/index recipe. The statewide V1/V2 cache binds 415 optical TIFFs. | Used as archival context. The notebook includes fallback windows that can extend past the named interval, and the composite lacks acquisition- and granule-level masks and lineage. |
| Legacy weather | Archived point weather collected using Open-Meteo and aggregated over five regional sites. The legacy column and filename conventions include ERA5 terminology. | Used in V1/V2 with a nominal five-day lag. The data have missing fields and historical release uncertainty. The point tables cannot reconstruct V3’s native hourly cells. [Regional CSV](AirQ_CV_Optimization/weather/era5_tn_clusters.csv) |
| V3 official Sentinel-5P OFFL Level‑3 | Queried the three named collections in Earth Engine with an authenticated project. Each scheduled window retains the raw candidate inventory, whole-orbit interval checks, and named signed measurement and diagnostic bands. | Verified V3A forecasting target with independent validity and contributor counts. Level‑2 reasons for rejected or unavailable measurements remain unresolved. |
| V3 native ERA5 | Queried ECMWF/ERA5/HOURLY through Earth Engine. Aggregated one complete UTC day for each issue, maintaining the native grid and hourly contributor support. | Retrospective predictor with the weather aggregate ending 120 days before forecast issue. The seven fields are 2 m temperature, 2 m dew point, 10 m u/v wind, surface pressure, boundary-layer height, and total precipitation. Daily fields require 24 contributors. The precipitation interval uses accumulation-end semantics. |
| V3B Sentinel-2 Level‑2A | Searched the Element 84 Earth Search sentinel-2-l2a STAC collection. Read only required image windows. Retrieved historical native JP2 assets through the separately recorded fallback where needed. | Verified as bounded optical context, with spectral order, radiometry, cloud/mask support, acquisition/generation lineage, counts and checksums. V3A forecasting uses gas history and ERA5. |
| Tamil Nadu boundary and analysis grid | Reused the pinned geoBoundaries ADM1 feature keyed by IN-TN. Recovered the actual reference transform from the sealed V3 arrays, records, and grid config. | EPSG:6933, 80 columns × 138 rows, 5 km, 5,211 state cells. North-up affine [5000, 0, 7355000, 0, -5000, 1715000]. Native ERA5 is EPSG:4326 at 0.25° with a 17-column × 23-row crop. Gas cell centers index native weather cells. |

The V3 target bands are tropospheric_NO2_column_number_density from COPERNICUS/S5P/OFFL/L3_NO2, CO_column_number_density from COPERNICUS/S5P/OFFL/L3_CO, and SO2_column_number_density from COPERNICUS/S5P/OFFL/L3_SO2. The renderer averages supported Level‑3 source values spatially on the fixed grid, uses the accepted-area threshold per orbit, and averages retained orbit contributions in each five-day interval. It preserves signed values. Missing cells remain NaN, with an explicit validity flag and zero contributor count. The stored counts describe accepted orbit support, so neighboring pixels can share information from the same swath.

[Original lineage and reuse audit](V3_DATA_REUSE_REPORT.md) · [Source inventory](V3_EXISTING_DATA_INVENTORY.md) · [Physical dataset contract and official source links](V3_DATASET_CONTRACT.md) · [Grid verification](V3_EARTHSEARCH_GRID_VERIFICATION.md)

## Project chronology

### Early archive and research design

The early effort tried to use historical gas composites, high-resolution optical context and weather to forecast across Tamil Nadu. The independent archive audit checked actual TIFF headers, masks, geometry and counts. It found that the Chennai-area and statewide archives had different footprints and support. The backed-up notebooks gave a plausible source ordering and fill behavior, but the TIFFs lacked enough metadata to confirm the original executed recipe for each file. The team kept the historical DC-Net and Dual Clock material as a source of hypotheses and an indicative presentation comparison.

The problem was most visible in SO₂. The statewide archive had no negative stored gas values, while the verified replacement retained sizeable negative SO₂ shares. More than half of the archive’s third band was zero in the pre-2023 comparison. Even an exact channel-order inference could not recover the original valid support. The scientific approach shifted from optimizing on this archive to building independent named targets and exact matched controls.

Early Phase 0 work set the audit and leakage rules. The subsequent S5P-only Dataset V2 work in the main workspace prepared a generation and intake route with a proposed Tamil Nadu ROI and signed-mask handling. The archived V2 residual models described below are a separate experiment. The verified 2019–2024 multiyear dataset used for the current benchmark is the later V3A reconstruction.

[Data provenance](docs/20_DATASET_PROVENANCE.md) · [V2 target audit](AirQ_CV_Optimization/V2_TARGET_AUDIT.md)

### Fresh Native Forecaster V1

Fresh V1 used a compact 207,750-parameter masked ConvGRU, 12 history steps, lagged optical and weather context, a climatology/damped anchor, and separate point and quantile heads. The seed-42 run used AdamW and mixed precision on the local GPU. It fit 2019–2023 and used the already-inspected 2024 period for checkpoint selection. Training plus validation took 366.33 seconds across nine epochs. The first epoch was selected, and the run stopped after eight subsequent epochs without improvement. Peak allocated tensor memory was 153.24 MiB, peak reserved memory was 214.00 MiB, and the run recorded no nonfinite-loss, gradient or out-of-memory event.

At five days, the archived-band R² values were approximately 0.4127, 0.3996 and 0.0396 in candidate NO₂/CO/SO₂ order. The learned model’s average climatology skill was +0.0619%, versus +0.1196% for the initialized damped anchor. V1 established a reproducible model and experiment trail. It earned no promotion over the damped anchor. The earlier Review 2 deck remains an indicative reference because equivalence of targets, masks and scoring was never established.

| Review 2 historical R² reference | 5 days | 30 days | 60 days | 120 days |
|---|---:|---:|---:|---:|
| NO₂ | 0.455 | 0.434 | 0.415 | 0.367 |
| CO | 0.758 | 0.761 | 0.757 | 0.737 |
| SO₂ | −0.026 | −0.049 | −0.041 | −0.034 |

[Training report](AirQ_CV_Optimization/V1_TRAINING_REPORT.md) · [Metrics](AirQ_CV_Optimization/V1_METRICS.csv) · [PPT comparison](AirQ_CV_Optimization/V1_PPT_COMPARISON.csv) · [Diagnostics](AirQ_CV_Optimization/V1_DIAGNOSTICS.md)

### Controlled V2 archive experiments

V2 first checked every statewide gas TIFF against the V1 cache lineage. The physical-target audit failed. Subsequent experiments used the archive’s stored values as exploratory targets. The controlled matrix retained A0 damped persistence and compared Ridge residuals, a zero-initialized 17,770-parameter ConvGRU correction, a shorter-history variant, and separate optical and weather ablations. The evaluation used identical target support and paired temporal blocks in the 2022 and 2023 folds. The 2024 benchmark configuration was locked before its development comparison.

The corrections did not pass the repeated-fold promotion criteria. A0 remained the strongest defensible archived-value control. The key lesson was that improving a neural architecture could not fix the signed-value, retrieval-support and source-identity problems in the target itself.

[V2 implementation and results](AirQ_CV_Optimization/experiments/V2_ARCHIVE_20261123/V2_IMPLEMENTATION_REPORT.md) · [Ablation scores](AirQ_CV_Optimization/experiments/V2_ARCHIVE_20261123/V2_ABLATION_RESULTS.csv)

### V3 physical reconstruction pilot and optical recovery

The V3 pilot first recovered and froze the real geospatial grid. Authentication and the live export verified **24 Sentinel-5P outputs over eight windows and two native ERA5 outputs**. The pilot proved band identity, signed values, mask/count agreement, source provenance, aligned grid and exact temporal semantics. It established the processing recipe used for the subsequent reconstruction.

The optical work took a separate route through Earth Search. A bounded 2 × 2 tile produced 12 spectral/index fields with full validity. Its first estimator uses a fixed 60 m nearest-sampling approximation, so it cannot be described as exact area-weighted native-resolution aggregation. Later work used native pixel overlaps and a canonical V3 feature schema, verified calibrated historical JP2 inputs, and preserved cloud support, exact source IDs and timestamps. The six-granule January 2021 native cold run took 759.03 seconds for a 5 × 5 footprint. The exact cache replay took 5.76 seconds and preserved all values, masks and contributor counts. A November 2022 JP2 case was also independently replayed. Full statewide optical reconstruction remains a separate V3B experiment.

[Original pilot](V3_PILOT_DATA_VALIDATION.md) · [Earth Search discovery and first export](V3_EARTHSEARCH_LIVE_PILOT.md) · [Radiometry](V3_S2_RADIOMETRIC_VALIDATION.md) · [Native replay and scale test](V3_MULTIGRANULE_VALIDATION.md)

### Contiguous 2023 V3A pilot

The 2023 pilot restricted itself to complete intervals inside the calendar year. On the phase anchored to January 1, 2019, that gave 72 intervals from January 5 through December 31 exclusive. It verified **288 outputs** with zero failed rows. The starting audit identified 26 older compatible outputs for future reuse and no already-verified 2023 outputs. Coverage was 92.56% for NO₂, 98.38% for CO and 92.84% for SO₂. SO₂ retained 144,603 negative observations, 41.51% of valid cells.

The export took 25 minutes 40 seconds elapsed and saved 43.68 MiB of verified row payloads plus metadata. The exploratory 2023 baselines measured 87 model/product/horizon rows. Three long-lead Ridge rows lacked enough chronological inner-validation support. Damped persistence beat the early-year harmonic climatology on all 18 pollutant–lead combinations. LightGBM gave exploratory CO gains at 10, 15 and 30 days. The early-year climatology extrapolated into unseen seasons, so the work proceeded to a full multiyear test. An ill-conditioned single-precision Ridge fit was retained as a diagnostic, then repeated in double precision with the same split and penalties. The published fit emitted zero of those numerical warnings.

[Pilot run and resource receipts](V3A_CONTIGUOUS_PILOT_REPORT.md) · [Pilot quality](V3A_DATASET_QUALITY_REPORT.md) · [Pilot results and limitations](V3A_MODEL_READINESS.md)

### Completed 2019–2024 V3A reconstruction

The multiyear plan verified and reused 314 rows, including the 288 pilot outputs. It exported and verified 1,438 new rows. The 438 consecutive five-day intervals start on January 1, 2019 and end on December 30, 2024 exclusive. December 30–31 are the explicit two-day calendar tail outside the complete five-day lattice. Cross-year windows are retained in the archive and excluded as labels wherever they straddle an evaluation boundary. The completed archive has 438 rows each for NO₂, CO, SO₂ and ERA5, with zero unresolved export failures.

The reconstruction used serial, resumable batches after Earth Engine reported restricted mode. Single-window memory and transport interruptions were retried within the recorded budget. The first preflight estimated about three worker-hours and 217 MiB. The final report records a 5.37-hour first-to-last export span, 181.31 MiB of verified raster transfer and 215.32 MiB of new saved rows and receipts. Wall-clock measurements include interruptions. Cloud Monitoring access was denied for tagged compute usage, so compute-unit use and billing remain unknown.

The December 12, 2019 SO₂ interval initially stopped the run because Earth Engine listed two nominal revisions of orbit 11246. Public Copernicus metadata did not identify a matching canonical OFFL revision. On resumption, both candidates were rendered separately on the exact V3 grid. Each supplied **zero accepted in-domain cells in all five fields**. This verified that excluding both would leave the saved target, mask and counts numerically unchanged. The repaired window passed the original checks with 5,039 valid cells. The full source inventory, exact candidate-array digests, original failure, and correction are preserved.

The annual audit reports coverage, missingness, signed and zero fractions, central tendency, contributor support and usable forecast joins. One notable transition was 2020–2021, when the CO median fell by 0.54 pooled standard deviations and SO₂ validity fell by 5.74 percentage points. The largest seasonal contrasts were in September–November. The inventory also shows processor and algorithm changes. These comparisons describe the archive and cannot isolate retrieval, sampling, and atmospheric causes.

[Annual and seasonal quality report](V3A_MULTYEAR_DATA_QUALITY.md) · [Orbit repair evidence](experiments/V3A_MULTIYEAR_20261125/orbit_11246_followup/resolution.json) · [Preservation and completion receipt](experiments/V3A_MULTIYEAR_20261125/delivery_verification.json)

### V3A residual research through V3F

| Phase | Result and consequence |
|---|---|
| V3A residual | Chronological gas-history and meteorological residual corrections did not justify a neural experiment. A small five-day NO₂ bias correction remained an exploratory comparator. [Decision](V3A_NEURAL_DECISION.md) |
| V3B | Bounded static Sentinel-2 context failed to give repeatable additional skill on matched support. [Decision](V3B_RESEARCH_DECISION.md) |
| V3C | Longer histories improved simpler probes but failed against frozen controls in both years. The dynamic Sentinel-2 pilot cleared the vintage check and fell below training support after native cloud masking. [Decision](V3C_RESEARCH_DECISION.md) |
| V3D | Archived GFS prior-cycle wind and rain produced marginal SO₂ gains over B3, with the 2023 interval crossing zero. NO₂ and CO failed to meet the two-fold promotion rule. [Decision](V3D_RESEARCH_DECISION.md) |
| V3E | Complete forecast rainfall added +0.03% and −0.01% MSE skill over V3D in 2022 and 2023. The full ventilation and transport matrix lacked source coverage. [Decision](V3E_RESEARCH_DECISION.md) |
| V3F | Official CAMS prior-cycle coverage stopped 12 hours short on all 144 locked five-day issues. Forecast scoring was unrun. [Decision](V3F_RESEARCH_DECISION.md) |

The final system consolidates these experiments and freezes the simplest methods with defensible repeated evidence. Later work requires justified new information or independent confirmation. It does not depend on further optimization of the reused folds.

## Forecasting protocol and measured result

For issue t and lead h, the target is the complete five-day interval [t + h − 5 days, t + h). Eligible gas history requires a completed interval, a ten-day retrospective lag, and any later recorded Level‑3 processing timestamp. Weather ends 120 days before issue. The comparison shares exactly the same eligible origins and valid target mask across all models. Missing recent gas history can use the preset climatology fallback.

| Benchmark | Train | Evaluate |
|---|---|---|
| Fold 1 | 2019–2021 | 2022 |
| Fold 2 | 2019–2022 | 2023 |
| Frozen development benchmark | 2019–2023 | 2024 |

Seasonal climatology, damping, imputation and standardization are fitted within their allowed training periods. Ridge penalties are selected inside the chronological inner fold. B0 is seasonal harmonic climatology. B1 is latest valid persistence with B0 fallback. B2 damps the recent anomaly back toward climatology. B3 fits a Ridge residual to B2. B4 fits a small LightGBM residual to B2. The tables contain MAE, RMSE, R², skill versus B0/B1/B2, origin counts and valid observation counts, plus spatial and temporal pattern metrics. Separate tables show season, region, history support, and elevated-column performance.

All **270** main comparison rows measured, across five methods, three pollutants, six horizons and three folds. Whole-map temporal-block resampling preserves spatial dependence within a forecast origin. The code withholds intervals with too few blocks. Reported intervals are exploratory and unadjusted for multiple comparisons.

| Pollutant | Lowest pooled RMSE in the 2022–2023 folds | Interpretation |
|---|---|---|
| NO₂ | B2 at all six horizons | Damped persistence is the baseline to beat. |
| CO | B0 at 5, 10 and 15 days. B2 at 30, 60 and 120 days. | Reliable corrections need to beat both controls, especially at short leads. |
| SO₂ | B3 at all six horizons | Ridge is a useful challenger. Its advantage over B2 did not repeat at every lead, and block uncertainty limits promotion. |

At CO leads of 10, 15 and 30 days, B4’s skill against B2 was **+1.10%, +1.34%, +4.54% in 2022**, **−8.91%, −9.29%, −10.64% in 2023**, and **+9.14%, +6.86%, +6.50% in 2024**. Every corresponding block interval includes zero. The completed study separates B4 weather effects, native versus state-mean meteorology, recent gas and seasonal inputs, tree capacity, and pooled versus horizon-specific prediction. The pilot’s CO result is therefore a hypothesis about recoverable signal, not a validated general advantage.

[Frozen protocol](V3A_EVALUATION_PROTOCOL.json) · [All metrics](V3A_BASELINE_RESULTS_MULTYEAR.csv) · [Pre-2024 rankings](experiments/V3A_MULTIYEAR_20261125/evaluation/pre2024_benchmarks.csv) · [Measured LightGBM analysis](V3A_LIGHTGBM_ANALYSIS.md)

## Next authorized boundary

1. **Keep the frozen system and evaluation contract.** The target remains a signed satellite column over the exact five-day support. Preserve 2024 evidence and all prior experiments. Treat Review 2 as indicative unless its protocol can be matched.
2. **Prepare independent inputs before opening targets.** Use the preregistered duration and support checks. Identify an authorized unseen date range with auditable release evidence and enough consecutive issues through 120 days. Seal every forecast and receipt before scoring.
3. **Perform a one-time independent confirmation only after explicit authorization.** Report the full 18-case family under the frozen criteria, including failed and inconclusive cases. The 2022–2023 results informed model selection and cannot provide independent confirmation.

## Reproduction and verification

Run these target-free or pre-2024-scoped commands from the workspace root in PowerShell.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
$run = "experiments\AIRQ_ASTRA_FINAL_SYSTEM_20261126"
& $py -m V3_EXPORT_PIPELINE.final_fit
& $py -m V3_EXPORT_PIPELINE.final_profile
& $py -m V3_EXPORT_PIPELINE.final_forecast --bundle "$run/bundle" --issue "$run/synthetic_issue" --out "$run/forecast_preview" --controls
& $py -m V3_EXPORT_PIPELINE.final_report
~~~

Use an unused output directory for each synthetic forecast. The full multiyear baseline entry point and archive audit cover published 2024 development evidence, so they fall outside the current scoped workflow. V1’s checkpoints and V2’s fold locks remain in their original directories.

[Dataset manifest](V3A_MULTYEAR_DATASET_MANIFEST.csv) · [Final system commands and readiness](AIRQ_ASTRA_FINAL_MODEL.md) · [Independent evaluation protocol](AIRQ_ASTRA_INDEPENDENT_EVALUATION_PROTOCOL.md)

## Independent readiness and academic retrospective path · 26 November 2026

The first independent readiness audit screened 20 calendar-complete periods. The subsequent availability audit verified selected CDS, ARCO and Copernicus delivery records. It found incomplete issue-time ERA5 provenance and no eligible operational confirmation cohort. A frozen-bundle fixture showed ERA5 dependence only for SO₂ at five days. Verified weather support still applies to all 18 cases in the original operational protocol. Prospective confirmation remains its own study with 96 consecutive issues and a 595-day interval through the final target. [Readiness](AIRQ_ASTRA_INDEPENDENT_READINESS.md) · [Availability resolution](AIRQ_ASTRA_AVAILABILITY_RESOLUTION.md)

The academic study is separately preregistered for the full structural set of 17 weather-independent cases, with the SO₂ five-day row explicitly excluded before scoring. Use 96 issues from 5 March 2025 to 23 June 2026 UTC and windows ending no later than 21 October 2026 UTC. The predictor archive starts on 4 January 2025. Only fixed rosters with consistent processing and pinned ingestion clocks enter the last-finite history at or before issue. The target mask uses valid signed columns within the frozen domain on identical support for forecasts and controls. Retain the fixed models, original comparison rules, empirical bands and conservative 18-slot paired bootstrap adjustment. Archived revisions, left-censored gas history and the mask limit the independent claim to retrospective performance. [Retrospective protocol](AIRQ_ASTRA_RETROSPECTIVE_VALIDATION_PROTOCOL.md) · [Sealed run config](AIRQ_ASTRA_RETROSPECTIVE_RUN_CONFIG.json)

At this readiness stage, all 356 target windows had metadata rosters. The isolated predictor role planned 315 composites, with 278 overlaps eligible for later forecasting only after their causal lag and source cutoffs. The original estimate was about 2.40 active serial hours and 85 MiB of transfer for the 671 separately rendered rows, with restricted-mode delays and verification overhead additional. The readiness audit had conducted no acquisition, target reads or scoring. The planned 30 November 2026 issue was a separate live predictor-only rehearsal under its own authorization. [Readiness audit](experiments/AIRQ_ASTRA_RETROSPECTIVE_PREPARATION_20261126/outputs/metrics/data_audit.json) · [Rehearsal plan](AIRQ_ASTRA_PROSPECTIVE_REHEARSAL_PLAN.md)

At the November 26 readiness stage, the proposed academic path required isolated predictor custody, 96 sealed forecasts and separate target authorization. The operational pathway retains its separate timing, provenance, custody and authorization gates.

## V4.10 supplementary retrospective evaluation · 30 November 2026

Independent custody was unavailable. The user authorized a separately scoped single-analyst archive replay of the fixed cohort. The original replay verified 174 predictors and stopped when all 19 exact pinned NO₂ assets for 21–26 October 2025 showed zero accepted support on the 5,211-cell domain. This window also serves as a label at each NO₂ horizon. The original protocol's positive-support rule remains failed.

The authorized supplementary protocol retained all 96 scheduled issues, all 17 ERA5-independent cases, and the same pinned source versions, model, calibration and comparisons. A complete pinned raster with independently verified zero support remains missing. The archive replay verified 315 predictors and reproduced the 96 forecast snapshots and maps bit for bit. After separate target consent, it reused 278 overlaps and acquired 78 target-only composites. Each NO₂ horizon had 95 scorable issues. Every other included horizon had 96. SO₂ at five days remains the registered weather-dependent exclusion.

The sealed one-time score passed the point criterion with six non-inferiority passes and 11 equalities. It established zero primary improvements. CO at 120 days had the narrowest adjusted lower bound at −0.999696% against a −1% margin. Empirical interval coverage passed in 15 cases and failed for CO at 5 days (84.928%) and 120 days (82.042%) against the preregistered 85% floor. These estimates describe conditional archive performance. Independent blinding and historical operational verification were unavailable.

One-time scoring and independent arithmetic checks took 32.83 seconds. The target stage recorded 25.13 MB of raster responses and 20 minutes 44 seconds between the first and last rendering attempts. After execution, the scope, forecasts, all 356 target receipts and payloads, 81 frozen predecessor seals and 4,422 predecessor cache files verified. The scoring marker and outputs are sealed, and the original prospective protocol remains in place. [Supplementary protocol](AIRQ_ASTRA_MISSINGNESS_SUPPLEMENT_PROTOCOL.md) · [Evaluation report](C:/Users/antor/AppData/Local/AirQAstra/SingleAnalystRetrospective-20261130/experiments/AIRQ_ASTRA_MISSINGNESS_SUPPLEMENT_20261130/evaluation/AIRQ_ASTRA_RETROSPECTIVE_FINAL_REPORT.md) · [Verification receipt](C:/Users/antor/AppData/Local/AirQAstra/SingleAnalystRetrospective-20261130/experiments/AIRQ_ASTRA_MISSINGNESS_SUPPLEMENT_20261130/evaluation/AIRQ_ASTRA_RETROSPECTIVE_VERIFICATION.json)

## Final research delivery · 30 November 2026

The release attributes 14,600 saved evidence rows to their source, scope and target contract. Review 2 remains indicative and physically unmatched. The compact archive includes the frozen bundle, permitted fixture, dependency lock, measured result tables, three vector and 340 dpi figures, and integrity tooling. An isolated extraction verified 102 distributed files, reproduced the five inference arrays bit for bit and regenerated eight publication files with identical hashes. The V3 suite passed 119 tests. The delivery used saved scores and added zero target scoring runs. [Report][research-report] · [Roadmap][research-roadmap] · [Package][research-package] · [SHA-256 manifest][research-manifest]

## Final scientific audit · 1 December 2026

The audit verified all 105 delivery digests, 22 sealed scoring artifact digests, 315 release metadata records, 278 causal overlaps, 1,632 issue–case target and support records, and 51 matched metric identities. CO 120-day non-inferiority cleared the −1% margin by 0.0003040361 percentage points with four nominal 24-issue blocks. The CO 5- and 120-day empirical coverage failures remain in force. Both coverage intervals include the point threshold, so the failures do not establish statistically significant undercoverage. The 25.60 s predictor phase measured verified loading, inference, bitwise replay and sealing. Pure warmed CPU inference was measured separately. [Scientific audit][scientific-audit] · [Closure and errata][scientific-closure]

## Corrected submission and final closure · 1 December 2026

All mandatory V5.1 audit corrections are resolved in the submission edition. Its verification reconciles every source record, preserves all 14,600 predecessor entries apart from the explicitly corrected metadata labels, and verifies the 105 predecessor artifact hashes. The ZIP extraction verified 113 package files, regenerated the amended table and figure outputs with identical digests, and reproduced five frozen fixture arrays bit for bit. The V3 suite passed 119 tests, and all five catalogue regression tests passed. The historical release and audit remain separate. [Submission README][submission-readme] · [Submission verification][submission-verification] · [Closure][submission-closure]

[research-report]: C:/Users/antor/AppData/Local/AirQAstra/SingleAnalystRetrospective-20261130/experiments/AIRQ_ASTRA_RESEARCH_DELIVERY_20261130/AIRQ_ASTRA_FINAL_RESEARCH_REPORT.md
[research-roadmap]: C:/Users/antor/AppData/Local/AirQAstra/SingleAnalystRetrospective-20261130/experiments/AIRQ_ASTRA_RESEARCH_DELIVERY_20261130/AIRQ_ASTRA_RESEARCH_ROADMAP_AND_STATUS.md
[research-package]: C:/Users/antor/AppData/Local/AirQAstra/SingleAnalystRetrospective-20261130/experiments/AIRQ_ASTRA_RESEARCH_DELIVERY_20261130/AIRQ_ASTRA_REPRODUCIBILITY_PACKAGE.zip
[research-manifest]: C:/Users/antor/AppData/Local/AirQAstra/SingleAnalystRetrospective-20261130/experiments/AIRQ_ASTRA_RESEARCH_DELIVERY_20261130/AIRQ_ASTRA_FINAL_ARTIFACT_MANIFEST.json
[scientific-audit]: C:/Users/antor/AppData/Local/AirQAstra/SingleAnalystRetrospective-20261130/experiments/AIRQ_ASTRA_SCIENTIFIC_AUDIT_20261201/AIRQ_ASTRA_FINAL_SCIENTIFIC_AUDIT.md
[scientific-closure]: C:/Users/antor/AppData/Local/AirQAstra/SingleAnalystRetrospective-20261130/experiments/AIRQ_ASTRA_SCIENTIFIC_AUDIT_20261201/AIRQ_ASTRA_PROJECT_CLOSURE.md
[submission-readme]: C:/Users/antor/AppData/Local/AirQAstra/SingleAnalystRetrospective-20261130/experiments/AIRQ_ASTRA_SUBMISSION_20261201/README.md
[submission-zip]: C:/Users/antor/AppData/Local/AirQAstra/SingleAnalystRetrospective-20261130/experiments/AIRQ_ASTRA_SUBMISSION_20261201/AIRQ_ASTRA_SUBMISSION_20261201.zip
[submission-closure]: C:/Users/antor/AppData/Local/AirQAstra/SingleAnalystRetrospective-20261130/experiments/AIRQ_ASTRA_SUBMISSION_20261201/audit/AIRQ_ASTRA_PROJECT_CLOSURE.md
[submission-verification]: C:/Users/antor/AppData/Local/AirQAstra/SingleAnalystRetrospective-20261130/experiments/AIRQ_ASTRA_SUBMISSION_20261201/CORRECTION_VERIFICATION.json


## V7.4 surface measurement-integrity amendment · 4 December 2026

V7.2's +22.51% and +9.35% MSE skill at 1 h and 3 h remain recorded for the Arumbakkam archive representations. They cannot establish a genuine quarter-hour information gain. V7.4 verified almost complete phase-locked repetition in PM₂.₅ and PM₁₀ in 2022 and 2023, with no equivalent signature in the available gas channels. The responsible processing stage is unresolved. The 1,345-record AtmoSud sample demonstrates a viable external validated quarter-hour cadence reference. Its station instrument epoch and independent corroboration remain open, and it does not authenticate Chennai.

Further model development is paused pending a qualified new input. The December capture and February 2027 confirmation remain unchanged, and the restricted V7.2 files remain locally protected with cloud exposure undetermined. [Claim–evidence supplement](experiments/AIRQ_ASTRA_V7_4_MEASUREMENT_INTEGRITY_20261204/V74_CLAIM_EVIDENCE_MATRIX.csv) · [Research roadmap](experiments/AIRQ_ASTRA_V7_4_MEASUREMENT_INTEGRITY_20261204/V74_PREDICTIVE_INFORMATION_ROADMAP.md) · [Source and acquisition decision](experiments/AIRQ_ASTRA_V7_4_MEASUREMENT_INTEGRITY_20261204/V74_RESEARCH_GO_NO_GO_DECISION.md).

## V7.9 French six-hour competitive benchmark · 4 December 2026

The separately sealed eight-station retrospective benchmark used 1,692 matched pairs on 217 fresh 2025 dates. The fixed raw CAMS/MOS/Regional Ridge blend had simultaneous autumn gains of 20.1% against raw and 29.0% against MOS. The corresponding spring gains were inconclusive. The shrunken MOS correction improved over MOS in both folds, with inconclusive comparisons against raw. No candidate passed all promotion criteria. Elevated-event coverage and MOS-relative peak bias remained limiting. Two archived French IFS snapshots supplied finite surface and boundary-layer fields and no usable 925 hPa temperature. Neither operational delivery nor weather-aided skill was established. No Chennai model was fitted. Verified 876 predecessor hashes, no OpenAQ requests and no changes to the scheduled capture or independent February 2027 confirmation. [Decision](experiments/AIRQ_ASTRA_V7_9_REGIME_FUSION_20261204/V79_ARCHITECTURE_DECISION.md) · [Peak reliability](experiments/AIRQ_ASTRA_V7_9_REGIME_FUSION_20261204/V79_HIGH_POLLUTION_RELIABILITY.md) · [Verification](experiments/AIRQ_ASTRA_V7_9_REGIME_FUSION_20261204/V79_VERIFICATION.json)

## V8.0 physical information and multi-pollutant feasibility · 4 December 2026

The six-pollutant French surface pilot matched 309 station–date–lead pairs over 12 dates. NO₂ qualified for a future larger raw/MOS competition, while CO and SO₂ each had three Marseille dates with raw regional forecasts. Recovered 925 hPa GFS temperature and four related pressure or wind quantities from two original archived cycles. On V7.9's exposed panel the fixed blend's extra peak underprediction relative to MOS was 1.99 and 1.38 µg/m³, with both raw and Regional Ridge components contributing. The fresh 2026 PM₂.₅ verification and history screen failed. No new model or calibration was fitted. The additional Chennai column predictor job remained queued at the bounded checkpoint and the locked five-day window gate remained failed. Verified 930 predecessor artifact hashes and unchanged Arumbakkam and February 2027 protocols. [Research decision](experiments/AIRQ_ASTRA_V8_0_PHYSICS_MULTIPOLLUTANT_20261204/V80_RESEARCH_DECISION.md) · [Pollutant matrix](experiments/AIRQ_ASTRA_V8_0_PHYSICS_MULTIPOLLUTANT_20261204/V80_POLLUTANT_RESEARCH_MATRIX.csv) · [Verification](experiments/AIRQ_ASTRA_V8_0_PHYSICS_MULTIPOLLUTANT_20261204/V80_VERIFICATION.json)

## V8.1 competitive surface gas benchmarks · 5 December 2026

The first larger surface comparison qualified seven French NO₂ monitors at 1, 3, 6, 12 and 24 h, two CO sites and three SO₂ sites at 6 h. Matched features from 311 issued-weather archive cycles did not demonstrate incremental gain over NO₂ MOS. The SO₂ history correction improved autumn MSE against raw CAMS by 27.3% with simultaneous evidence, while spring, transfer and stronger-control results prevented promotion. CO persistence was competitive and the raw-reference correction worsened error. No method passed the preregistered promotion gates. The saved Chennai job returned 185 forecast fields and retained the original 108-of-120-hour failure. Fresh UK AURN PM₂.₅ supplies verifiable hours with two supported high episodes and no promotion evidence. Preserved 991 predecessor hashes, all four collector tasks and the frozen February candidates, with zero OpenAQ requests. [Results](experiments/AIRQ_ASTRA_V8_1_COMPETITIVE_GASES_20261205/V81_RESULTS_AND_DECISION.md) · [Combined matrix](experiments/AIRQ_ASTRA_V8_1_COMPETITIVE_GASES_20261205/V81_POLLUTANT_PERFORMANCE_MATRIX.csv) · [Verification](experiments/AIRQ_ASTRA_V8_1_COMPETITIVE_GASES_20261205/V81_VERIFICATION.json)

## V8.2 predictability and independent review · 5 December 2026

The frozen surface diagnostics decomposed 8,522 station–origin prediction rows. NO₂ 03 UTC persistence beat 06 UTC in both V8.1 seasons and on a separate 65-case November 2024 no-fit panel, where MOS remained strongest. CO raw error shifted from spring bias toward correlated autumn date errors. The measured Gonfreville–Le Havre SO₂ contrast was several times the raw CAMS contrast. Fresh 2024 French PM₂.₅ intervals contained only 13 and 6 qualifying conservative episode starts, and the high-event fitting gate remained closed. The registered 96 h Chennai geometry study keeps the original 120 h target and operator qualification unchanged. No forecasting models were fitted, no new network requests were made and the independent and December collector protocols remained frozen. [Decision](experiments/AIRQ_ASTRA_V8_2_PREDICTABILITY_20261205/V82_PREDICTABILITY_DECISION.md) · [Research review instructions](experiments/AIRQ_ASTRA_V8_2_PREDICTABILITY_20261205/V82_REVIEW_README.md) · [Review archive](AIRQ_ASTRA_V82_INDEPENDENT_REVIEW.zip)

## V8.3 phase-aware NO₂ and physical source qualification · 6 December 2026

The original NO₂ support gate admitted zero stations. The separately registered metadata-only coverage amendment added January and August 2024 and restored six-station support. Across 757 six-hour cases, 03 UTC persistence improved over 06 UTC by 37.91% and 43.15% MSE, with positive family-wise lower bounds at 3-, 5- and 10-day block lengths. The phase-aware MOS residual did not establish improvement over MOS and failed southward transfer. The tested ozone addition worsened the matched phase model in both folds. Drax generation and plan records lacked verified release time, independent local CO backgrounds remained unqualified, and two emerging UK PM₂.₅ episodes fell short of the warning gate. ADS advertised all 137 gas levels and paired surface pressure for both 96-hour Chennai probes. Historical delivery and scene-level operator qualification remained open. Verified 1,134 predecessor seals, 410 review archive hashes, 415 local tests and the unchanged December and February protocols. [Results and decision](experiments/AIRQ_ASTRA_V8_3_PHASE_AND_SOURCES_20261206/V83_RESULTS_AND_DECISION.md) · [Physical acquisition audit](experiments/AIRQ_ASTRA_V8_3_PHASE_AND_SOURCES_20261206/V83_PHYSICAL_AND_EVENT_AUDIT.md) · [Verification](experiments/AIRQ_ASTRA_V8_3_PHASE_AND_SOURCES_20261206/V83_VERIFICATION.json)

## V8.4 US emissions and Chennai observation operator · 6 December 2026

EPA CAMPD returned 336 unit-hours at Gibson and Antelope Valley, including 288 full measured SO₂ unit-hours. Co-registered AQS receptor and candidate-reference samples and the original HRRR 3 km wind snapshot exposed below-detection support, unresolved source clocks and contingent background geometry. The CEMS archive supports retrospective use with further provenance and temporal coverage, while first publication and operational source state remain unverified. Medford's 155 valid daily PM₂.₅ values yielded two emerging episodes and failed the two-year and event support gates. Chennai full 137-level NO₂, CO and SO₂ profiles passed internal archived-column closure at two synthetic overpass brackets. The actual satellite observation operator still requires scene-specific ancillary data. No model fit, promotion, protected target access or OpenAQ request occurred. Verified 422 tests, 1,207 prior artifact entries and the unchanged collector and February confirmation. [V8.4 research decision](experiments/AIRQ_ASTRA_V8_4_PHYSICAL_SOURCES_20261206/V84_RESEARCH_DECISION.md) · [Verification](experiments/AIRQ_ASTRA_V8_4_PHYSICAL_SOURCES_20261206/V84_VERIFICATION.json)


## V8.5 industrial receptors and native satellite alignment · 6 December 2026

Martin Lake and Mill Creek each supplied two near SO₂ receptor series in both sampled windows. Clock, independent upwind background and seasonal transport support remain unresolved. The native Chennai orbit audit checked 36 Level-2 footprints. CAMS-to-retrieval operators were complete at four NO₂ and two CO footprints, with 13 additional common-pressure comparisons. SO₂ had verified geometry, scan time and QA, with the native kernel incomplete. Two monitored smoke windows yielded one qualifying onset each and fell short of the warning gate. Forecast skill and operational availability remain unestablished. All 433 tests passed, 1,295 predecessor seals verified and the scheduled collector and February confirmation remained unchanged. No OpenAQ request, protected target access, fit or scoring occurred. [Research decision](experiments/AIRQ_ASTRA_V8_5_RECEPTORS_AND_L2_20261206/V85_RESEARCH_DECISION.md) · [Verification](experiments/AIRQ_ASTRA_V8_5_RECEPTORS_AND_L2_20261206/V85_VERIFICATION.json)

## V8.6 clock-aligned industrial sources and Chennai two-orbit qualification · 7 December 2026

The EPA standard clocks aligned four 2024 seasonal samples at Martin Lake and Mill Creek. Airport winds and available measured emissions supplied 80 and 87 source–receptor pairs on ten and five dates. Neither cluster had a geometrically upwind paired series. Mill Creek's July and October near-receptor records had unresolved QAPP qualifiers. The original 02.05.00 SO₂ kernels supported three complete and two common-pressure model equivalents across two native Chennai overpasses. A second-date NO₂ case completed, and four second-date CO cases failed QA. The 96-hour benchmark and 120-hour frozen gate remained closed. A read-only Arumbakkam audit found nine measurement receipts for 11 closed slots, with two absent and 32 distinct eligible quarter-hours. All 438 tests passed. No ancillary audit issued an OpenAQ request, accessed protected targets, or fitted or scored a forecasting model. [V8.6 decision](experiments/AIRQ_ASTRA_V8_6_QUALIFICATION_20261207/V86_RESEARCH_DECISION.md) · [Verification](experiments/AIRQ_ASTRA_V8_6_QUALIFICATION_20261207/V86_VERIFICATION.json)

## V8.7 contrast identifiability, stack-height winds and Chennai inventory · 7 December 2026

A four-state EPA SO₂ roster found no geometrically opposing monitor within 75 km of the focal pairs. Martin Lake and Mill Creek yielded 258 and 152 hourly contrasts. Nine and four dates met their differential source-mass screen, below the seasonal and exposure gates. The EPA registry confirms a Louisville SO₂ QAPP lapse in the flagged sampling periods. Original HRRR f02 profiles bracketed the two published physical stack tops on one cycle, giving 10.37 and 7.55 m/s. The 2023 Chennai inventory found 67 of 91 disjoint 96-hour windows with four candidate-geometry days and advertised profiles per gas, with zero fully qualified scoring windows. SO₂ geometry is an exact-orbit proxy from an independently listed original asset. Arumbakkam had ten successful measurement receipts across 12 closed slots and 36 distinct eligible intervals as of 11:08 IST. No additional OpenAQ request, target access, fitting or scoring occurred. [V8.7 decision](experiments/AIRQ_ASTRA_V8_7_COVERAGE_20261207/V87_RESEARCH_DECISION.md) · [Verification](experiments/AIRQ_ASTRA_V8_7_COVERAGE_20261207/V87_VERIFICATION.json)

## V8.8 six-origin native-overpass support and forecasting stop · 7 December 2026

A frozen six-date NO₂ pilot decoded 48 native QA records, with 18 passing pixels on three dates and only two dates reaching the three-pixel minimum. Both supporting dates fell in January–June, below the registered threshold of four origins spanning both halves. Original kernel/pressure arrays were verified for 16 NO₂, three CO and eight SO₂ footprints. The paired archived CAMS job remained running within the bounded request window, so model pressure support and forecast scores were unavailable. The Arumbakkam audit found ten successful measurement receipts, two missing slots and one preflight failure through 11:43 IST. All 447 tests passed and 1,938 predecessor entries verified. No target values, training, scoring, new industrial acquisition or extra OpenAQ requests. [Decision](experiments/AIRQ_ASTRA_V8_8_NATIVE_OVERPASS_20261207/V88_RESEARCH_DECISION.md) · [Verification](experiments/AIRQ_ASTRA_V8_8_NATIVE_OVERPASS_20261207/V88_VERIFICATION.json)

## V8.9 cache-first satellite qualification and collector audit · 7 December 2026

The cached original Level-2 blocks gave five, 67 and zero late-year QA passes over three fixed-radius screens with zero network transfer. The archived four-date CAMS surface batch returned 32 verified fields. Three dates passed the pressure-domain minimum for NO₂. Across 44 cases, 19 NO₂, three CO and six SO₂ footprints had complete pressure-domain support. The original ADS profile was still running after the last bounded check, so full operators and the separate scoring gate remain unresolved. Nineteen requests returned 2,156,187 bytes. The V8.8 cost audit reconciled 323 requests and 201,432,096 bytes. Slot 12 consumed a claim before the clock guard failed and attempted zero HTTP. The collector, original gates and protected targets were preserved. All 450 tests passed and 1,998 predecessor entries verified. [Decision](experiments/AIRQ_ASTRA_V8_9_RECOVERY_20261207/V89_RESEARCH_DECISION.md) · [Verification](experiments/AIRQ_ASTRA_V8_9_RECOVERY_20261207/V89_VERIFICATION.json) · [Independent review archive](AIRQ_ASTRA_V89_INDEPENDENT_REVIEW.zip)

## V9.0 native profile recovery and fresh French surface NO₂ · 7 December 2026

The original ADS job returned all 4,932 registered chemistry profile fields on 137 levels. Two dates closed complete NO₂ operators, with 11 NO₂, three CO and six SO₂ footprints complete. Two late-year pressure-qualified dates needed at least 19.01 and 18.48 MB of additional kernel ranges, above their remaining caps. The 72-date column forecasting gate remained closed. In a separate fresh French six-hour evaluation, phase-anomaly Ridge lowered MAE but increased MSE by 0.53% and 1.68% versus Regional Ridge across July and August 2025. The comparison covered 390 rows on 58 unique dates and failed promotion. The read-only Arumbakkam snapshot separated 19 logged GETs from 20 budget reservations and found zero first captures within 60 minutes. No extra OpenAQ request or protected target access occurred. The portable V8.9 archive records the PyArrow and import-path correction while preserving original scientific evidence. [Decision](experiments/AIRQ_ASTRA_V9_0_PREDICTIVE_EVIDENCE_20261207/V90_RESEARCH_DECISION.md) · [Verification](experiments/AIRQ_ASTRA_V9_0_PREDICTIVE_EVIDENCE_20261207/V90_VERIFICATION.json) · [Portable review archive](AIRQ_ASTRA_V89_INDEPENDENT_REVIEW_PORTABLE.zip)

## V9.1 · value of local observations, fresh NO₂ latency replay and native kernel pricing · 7 December 2026

The exposed V9.0 NO₂ MAE/MSE discrepancy concentrated in a few high-error cases, particularly FR21038 and rare concentrations above training station P90. Nondeployable near-verification local NO₂ reduced matched MSE by 86.60% and 68.72%, with no corresponding advantage from concurrent regional peer averages. On a separately sealed 2023 chronology at seven stations, nominal one-hour rather than three-hour delivery gained 3.09% and 4.38% MSE against Regional Ridge across two 89-date folds, below the promotion threshold and with five-day simultaneous intervals crossing zero. Exact compressed-chunk pricing gave a current missing-payload cost of 36,819,761 bytes for two late Chennai origins. The separately sealed four-GET proposal was unexecuted, with column scoring still gated. The read-only Arumbakkam audit found 60 distinct quarters, no capture within an hour and 23 logged GETs under 24 reservations. No additional collection, acquisition or protected target access occurred. [Decision](experiments/AIRQ_ASTRA_V9_1_INFORMATION_VALUE_20261207/V91_RESEARCH_DECISION.md) · [Pollutant matrix](experiments/AIRQ_ASTRA_V9_1_INFORMATION_VALUE_20261207/V91_POLLUTANT_RESEARCH_MATRIX.csv) · [Verification](experiments/AIRQ_ASTRA_V9_1_INFORMATION_VALUE_20261207/V91_VERIFICATION.json)

## V9.2 · short-horizon observation value and high errors · 7 December 2026

The fresh 2021 French hourly NO₂ panel qualified a simulated 60-minute reporting delay for one-hour forecasts, with 28.9% and 26.2% MSE gains against the matched 180-minute Regional Ridge. At three hours only ideal zero delay qualified, with no supported scenario at 6, 12 or 24 hours. Subhour delay effects were unidentifiable from hourly measurements. Six-hour tail weighting lowered peak errors and increased ordinary RMSE. Conditional residual intervals improved descriptive high coverage, with no promoted tail or warning candidate. Fresh supplementary FR21038 windows contained three high events, all in summer 2023. Chennai had zero verified issue-available histories and zero catalogue candidates younger than seven days. Its four-GET proposal was deferred. The read-only Arumbakkam audit recorded 27 successful closed slots, 72 distinct admissible quarters and zero captures by 60 minutes. No extra GET, protected access or new provider data transfer occurred. [Decision](experiments/AIRQ_ASTRA_V9_2_FRESHNESS_AND_TAILS_20261207/V92_RESEARCH_DECISION.md) · [Delivery and requests](experiments/AIRQ_ASTRA_V9_2_FRESHNESS_AND_TAILS_20261207/V92_OPERATIONAL_OBSERVATIONS_AND_REQUESTS.md) · [Verification](experiments/AIRQ_ASTRA_V9_2_FRESHNESS_AND_TAILS_20261207/V92_VERIFICATION.json)

## V9.3 · matched availability competition and direct-feed proposal · 7 December 2026

The fresh 2017 French hourly NO₂ panel compared one- and three-hour concentration skill at four matched delays and on two separately fitted station holdouts. At 60-minute nominal delivery the adaptive representation gained up to 1.72% MSE over dense Regional Ridge, with intervals crossing zero and no promotion. Moving the same Ridge from 180 to 60 minutes gained 31.47%/27.04% at one hour and 11.55%/8.80% at three hours, with simultaneous five-day intervals above zero. Both warning fits failed episode support. High coverage and hidden already-elevated states remain limitations. The 22:11 IST read-only collector audit found 31 successful closed slots, 80 distinct eligible quarters, no first capture by 60 minutes and no hash mismatch. The custodian-approved upstream pilot remains a separate unexecuted proposal. The original Chennai and industrial SO₂ gates remain closed. [Decision](experiments/AIRQ_ASTRA_V9_3_MATCHED_COMPETITION_20261207/V93_RESEARCH_DECISION.md) · [Verification](experiments/AIRQ_ASTRA_V9_3_MATCHED_COMPETITION_20261207/V93_VERIFICATION.json) · [Independent review archive](AIRQ_ASTRA_V93_INDEPENDENT_REVIEW.zip)


## V9.4 · predictive-information procurement and stopping decision · 7 December 2026

V9.4 consolidated 761 existing numerical rows across six pollutants and 58 distinct target, unit and horizon keys. French one-hour NO₂ improved 27.04–31.47% in V9.3 with simulated 60- versus 180-minute observation availability. The best equal-availability representation gain was 1.72%, with its paired interval crossing zero. No cached route paired a qualified new input with fresh matched validation, so no model was fitted or scored. Repeated Arumbakkam archive values still invalidate the genuine quarter-hour interpretation of the V7.2 gains.

TNPCB's IEMS documentation identifies CPCB's CAAQMS API as the upstream ambient station route. V9.4 prefers a signed original delivery ledger and separately proposed a conditional three-day batched pilot capped at 289 GETs and 16 MB. Exact native bindings and written authorization remain pending. The original 4,033-GET proposal remains sealed. The 22:38 IST read-only Arumbakkam audit observed 32 of 35 closed slots successful, 80 eligible intervals, zero first captures by 60 minutes and zero hash mismatches. No additional GETs or communications occurred. Warning fitting, Chennai native-kernel acquisition and industrial SO₂ remain gated. [Decision](experiments/AIRQ_ASTRA_V9_4_INFORMATION_AND_DELIVERY_20261207/V94_RESEARCH_DECISION.md) · [Delivery audit](experiments/AIRQ_ASTRA_V9_4_INFORMATION_AND_DELIVERY_20261207/V94_DELIVERY_SOURCE_AUDIT.md) · [Verification](experiments/AIRQ_ASTRA_V9_4_INFORMATION_AND_DELIVERY_20261207/V94_VERIFICATION.json)


## V9.5 · portable review correction and external-data gate · 8 December 2026

The independent V9.3 review reported reproducing 152 forecast metric rows, 336 paired skill estimates and all 336 bootstrap intervals, without establishing equal-availability superiority. V9.5 verified a separately versioned portable archive with both import roots and PyArrow 25.0.1 in a fresh offline environment. Its 19 extracted focused tests and the 13 workspace receipt and evidence tests passed. V9.5 prepared three institutional requests and a synthetic-tested, inactive 289-GET fallback. A signed paired 72-hour CPCB/TNPCB publication ledger is preferred. The short-lead forecasting design separates latency, native-cadence and transport hypotheses and requires fresh chronological and geographic evaluation. The 00:34 IST Arumbakkam snapshot found 36 of 39 closed slots successful and zero of 88 intervals first captured within 60 minutes. Development is closed pending external evidence. No new acquisition, fits, scoring, OpenAQ requests or communications occurred. [Closure](experiments/AIRQ_ASTRA_V9_5_EXTERNAL_READINESS_20261208/V95_DEVELOPMENT_CLOSURE.md) · [Institutional checklist](experiments/AIRQ_ASTRA_V9_5_EXTERNAL_READINESS_20261208/V95_USER_APPROVAL_CHECKLIST.md) · [Portable archive](AIRQ_ASTRA_V93_INDEPENDENT_REVIEW_PORTABLE_V95.zip)
