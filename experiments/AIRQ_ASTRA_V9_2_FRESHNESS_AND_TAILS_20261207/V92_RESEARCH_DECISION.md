# AirQ-Astra V9.2 · observation freshness and high-error forecasting

The fresh French hourly NO₂ study established a useful gain at one hour under the simulated 60-minute delay. At three hours, only the ideal zero-delay scenario passed. No tested latency at 6, 12 or 24 hours passed the full gain criterion. The high-tail point candidates failed. A conditional residual interval improved coverage of high observations in both main folds, with inconsistent warning and site transfer.

## Forecast design and support

The main panel fit 2018–2019, reserved 2020 for calibration and scored the two halves of 2021 at six fixed EEA monitors. The fixed 09 UTC issue predicts the terminal hour ending at issue plus the horizon, including the next morning at 24 hours. Each horizon uses common signed observations, targets and station-date masks across methods and delay scenarios. Matched coverage at one, three and six hours was 963/1,016, 960/1,013 and 962/1,019 station-date cases in H1/H2. There were 179/182 date blocks at one through 12 hours and 178/181 at 24 hours. These are distinct dates with serial dependence. Five-day inference has 35–36 nominal nonoverlapping blocks per half. Ten-day sensitivity has 17–18.

Approved EEA source receipts provide verified hourly concentrations. A 2021 timestamp identifies a measurement interval, with no original publication clock in these files. Delay 0 assumes the entire hour ending at issue is instantly input-ready. The 60, 120 and 180 minute scenarios add or withhold genuine hourly records at the same issue. At this fixed integer issue time, 15 and 30 minutes admit the same hourly endpoints as 60 minutes. Their distinct effects are unidentifiable. The historical AtmoSud quarter-hour pilot establishes limited cadence feasibility. It has insufficient independent support and instrument provenance for this benchmark. [Forecast protocol](V92_FORECAST_PROTOCOL.json) · [Support](V92_SUPPORT.json) · [AtmoSud cadence qualification](../AIRQ_ASTRA_V7_4_MEASUREMENT_INTEGRITY_20261204/V74_NATIVE_DATA_SOURCE_FEASIBILITY.csv)

Ten cached NO₂ point archives showed zero origin overlap with either evaluation panel. V8.1 raw and MOS metrics remain separate historical 2025 references. [Cache audit](V92_CHEMISTRY_CACHE_AUDIT.json) · [Historical chemistry context](V92_HISTORICAL_CHEMISTRY_CONTEXT.csv)

## Latency × horizon

Regional Ridge with zero nominal delay, compared with the same fixed Ridge family at 180 minutes. Each cell shows H1 / H2. MAE and RMSE are µg/m³. The full table also evaluates diurnal climatology, persistence, damped persistence and local autoregression on the same observations.

| Lead | MAE | RMSE | Pooled R² | Temporal-anomaly R² | MSE skill vs 180 min | Largest delay meeting the preregistered gate |
| ---: | --- | --- | --- | --- | --- | --- |
| 1 h | 2.93 / 2.89 | 4.91 / 5.11 | 0.858 / 0.838 | 0.793 / 0.731 | +62.1% / +54.1% | 60 min |
| 3 h | 3.20 / 3.43 | 4.97 / 5.62 | 0.634 / 0.676 | 0.472 / 0.480 | +17.3% / +17.9% | 0 min, ideal scenario |
| 6 h | 3.82 / 3.83 | 5.69 / 5.98 | 0.451 / 0.603 | 0.259 / 0.397 | +7.2% / +8.3% | None |
| 12 h | 8.43 / 8.27 | 11.59 / 12.55 | 0.367 / 0.456 | 0.213 / 0.202 | +2.1% / +4.1% | None |
| 24 h | 8.51 / 7.55 | 11.31 / 10.35 | 0.473 / 0.458 | 0.270 / 0.191 | +5.0% / +4.3% | None |

At one hour and 60 minutes, MAE was 4.327/4.007, RMSE 6.720/6.482, pooled R² 0.733/0.740 and temporal-anomaly R² 0.615/0.565. MSE gains over Regional Ridge at 180 minutes were 28.9% and 26.2%, with five-day simultaneous intervals [14.5%, 43.2%] and [13.9%, 38.5%]. The 120-minute scenario failed to replicate with positive simultaneous lower bounds. The three-hour zero-delay intervals were [4.0%, 30.7%] and [8.5%, 27.2%]. The three-hour 60-minute point gains were 6.0% and 9.1%, with H1's five-day interval crossing zero. At six hours, even the ideal same-issue observation had a five-day interval [−2.2%, 16.6%] in H1. H2's was [2.0%, 14.6%]. The 12- and 24-hour gains failed practical or uncertainty criteria. Fifty thousand paired draws at each of three block lengths account for serial and same-date dependence. The comparison establishes information value in an archived replay. Production delivery remains unverified.

| Lead | 180 → 120 min MSE gain | 120 → 60 min gain | 60 → 0 min gain |
| ---: | --- | --- | --- |
| 1 h | +13.3% / +9.1% | +17.9% / +18.8% | +46.7% / +37.8% |
| 3 h | +4.5% / +2.3% | +1.6% / +6.9% | +12.0% / +9.7% |
| 6 h | +2.6% / +1.3% | +0.25% / +3.1% | +4.45% / +4.16% |
| 12 h | +2.3% / +2.1% | −0.18% / +1.3% | +0.04% / +0.77% |
| 24 h | +1.5% / +2.0% | +2.5% / +2.0% | +1.09% / +0.30% |

These adjacent-step point gains use the preceding delay arm as denominator and do not add. Regional Ridge and local-only Ridge have close RMSEs at the fastest scenario. These results provide no supported peer increment. At 24 hours in H2, damped persistence at 60 minutes had RMSE 10.096, below Regional Ridge at 10.362 on the same panel. [All forecasting metrics](V92_METRICS.csv) · [Paired simultaneous comparisons](V92_LATENCY_UNCERTAINTY.csv)

## Six-hour peak and warning tests

At a fixed 60-minute delay, tail weighting improved above-P90 MAE in both main halves but raised ordinary RMSE by 22% and 25%. Huber improved ordinary RMSE and worsened high-concentration MAE in both halves. No point candidate passed the joint threshold. P90 is sitewise and defined on fit data. It is an experimental concentration level with no regulatory meaning.

| Model or interval | All RMSE H1/H2 | High MAE H1/H2 | High signed bias H1/H2 | High 90% interval coverage H1/H2 | Mean width H1/H2 |
| --- | --- | --- | --- | --- | --- |
| Regional Ridge | 5.82 / 6.11 | 10.01 / 12.77 | −9.92 / −12.54 | 46.3% / 32.1% | 15.72 / 15.72 |
| Huber | 5.61 / 6.25 | 11.35 / 14.78 | −11.35 / −14.66 | 46.3% / 31.0% | 15.43 / 15.43 |
| Upper-tail weighting | 6.50 / 6.38 | 8.66 / 10.32 | −7.87 / −9.75 | 51.9% / 40.5% | 16.57 / 16.57 |
| Ridge with conditional residual intervals | 5.82 / 6.11 | 10.01 / 12.77 | −9.92 / −12.54 | 63.0% / 54.8% | 16.10 / 15.57 |

Conditional residual intervals kept the point predictions unchanged and improved high coverage by 16.7 and 22.6 percentage points on 54 and 84 high observations. Ordinary coverage changed from 90.4%/93.6% to 90.7%/92.7%. The conditional interval still missed many high observations. Above-P90 average precision changed from 0.220/0.222 to 0.222/0.232. Onset average precision changed from 0.064/0.099 to 0.064/0.075. The conditional alerts retained 35.7%/22.2% onset recall, with 7.2%/9.3% false alarms and 10.2%/5.8% precision. The issue-time latest-low risk set includes cases already elevated in the withheld issue-hour label. Endpoint onset here means low at the withheld issue hour and high at the terminal hour. The study cannot establish the first physical crossing. No candidate qualified for promotion.

FR21038 had no raw 2020 or 2021 rows. A separate supplementary evaluation therefore used January–March and July–August 2023, outside previously evaluated French NO₂ outcomes, with 2022 fitting and calibration. FR21038 contributed 88 winter and 60 summer matched cases. Winter had zero above-P90 cases and summer had three. Summer FR21038 high MAE was 25.78 µg/m³ for Regional Ridge, 29.97 for Huber and 22.53 for weighting. Site-wide RMSE was 7.95, 7.63 and 8.98, respectively. Three events and zero interval coverage provide insufficient support for station-specific promotion. The 2025 adverse cases stayed in earlier diagnostic evidence.

[Tail metrics and incidence](V92_TAIL_METRICS.csv) · [High-error contrasts](V92_TAIL_UNCERTAINTY.csv) · [Matched probabilities, alarms and intervals](V92_TAIL_PREDICTIONS.csv)

## Chennai decision and resource requirement

Defer the four kernel GETs. The pilot had 4 of 6 pressure-supported dates, 2 of 6 complete operators and zero qualified original-vintage histories. Among 358 catalogue geometry dates outside the pilot, zero had a recorded prior candidate younger than seven days at the forecast cycle. The closest catalogued histories were about 9.11 days old. There were 98/174 H1/H2 dates with a catalogue candidate within ten days, and 162/180 within twenty. These are archive and geometry upper counts. Current online status and the catalogue publication field alone do not establish availability of the exact version through the historical access path, or native pixel quality and pressure support.

Scaling the measured late-date layouts to 72 admissible dates implies 1.306–1.345 GB of kernels and 80.93 MB of profile bodies. The two late-date ancillary paths imply about 193 MB if their mean repeated at each date. The illustrative subtotal is about 1.58–1.62 GB, before failed candidate dates, target or history arrays, extra dates for dependence and vintage verification. Kernel and ancillary GETs alone could total about 468 if the sampled ranges per date repeated. The physical pilot is too small and lacks the histories needed to estimate joint qualification yield.

Official NO₂ documentation describes intended NRT Level-2 availability within about three hours and differences from OFFL processing. CDSE's public NRT retention is one month. The historical Google Earth Engine NRTI Level-3 collection records original product and processing identifiers. Its L3 processing timestamp does not certify that an exact version was publicly usable by a past issue. Gridded NRTI could be a separately registered predictor after original publication evidence and physical compatibility are checked. It cannot substitute the original kernels or prove the existing historical support gate. The feasible route is a documented original dissemination record with pinned versions, or a separately authorized prospective receipt log with versioned NRT assets and quality checks. Neither has a qualified local sample yet. [CDSE OData](https://documentation.dataspace.copernicus.eu/APIs/OData.html#query-by-publication-date) · [Sentinel-5P archive availability](https://documentation.dataspace.copernicus.eu/Data/SentinelMissions/Sentinel5P.html) · [NRT processing](https://sentiwiki.copernicus.eu/web/s5p-processing) · [Earth Engine NRTI NO₂ metadata](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S5P_NRTI_L3_NO2)

The preserved proposal SHA-256 is `3d345d9868eebb5616b33e9be67d638f29de397b512f92209ad254e6c57f1b84`. It requires explicit authorization for the four exact If-Match-guarded August and October S3 ranges, 36,819,761 bytes total, and the exact-span decoder preflight. It enables physical observation-operator qualification only. The registered scope excludes target access, retries, fitting and scoring. [Availability counts](V92_CHENNAI_AVAILABILITY.json) · [Original sealed proposal](../AIRQ_ASTRA_V9_1_INFORMATION_VALUE_20261207/V91_NATIVE_KERNEL_SUPPLEMENT_PROPOSAL.json)

## Operational Arumbakkam evidence

At 20:32:52 IST on 7 December, 27 of 30 closed slots succeeded, with an additional successful receipt in slot 30. Twenty-nine actual GETs include one metadata request. Thirty reservations were consumed, leaving 307 for 305 unissued slots. Slots 0 and 1 stayed missing. Slot 12 failed its clock preflight with zero GETs. All retained file hashes verified. The store held 211,106 bytes of the 80 MB allowance. There were 72 distinct eligible quarters and 410 repeated interval looks, all with identical reported values. Forty of 70 adjacent pairs repeated and three of 17 complete hours held four equal values.

First capture ranged from 75.1 to 345.1 minutes after interval end, with a median of 120.1 minutes. Zero of 72 arrived by 60 minutes and 26 by 120 minutes. A quarter ending at :15 waits 45 minutes to enter an hour-floored query, while :30, :45 and on-the-hour wait 30, 15 and zero minutes. These design floors explain part of the observed age. Fifty-five eventually eligible intervals were absent or ineligible on the first successful query covering them. The median first-success-to-capture gap was about 90 minutes across admitted intervals. That gap can include late upstream values, polling and validation. The 51 adjacent nonreturn brackets constrain observed lookup eligibility under this schedule, with no proof of original publication latency.

At 28 of 31 scheduled issues the most recent previously received measurement had median age 135 minutes. None was at most an hour old and 24 were at most three hours old. Median last-measurement-to-target spans were 3 h 15 min, 5 h 15 min and 8 h 15 min at nominal one-, three- and six-hour leads. The current PM₂.₅ feed supplies no evidence of the input freshness required to reproduce the French NO₂ one-hour benefit. The predictor-only collection remains unscored. [Collector audit](V92_COLLECTOR.json) · [Source review and revised requests](V92_OPERATIONAL_OBSERVATIONS_AND_REQUESTS.md)

The forecasting workload took 17.34 seconds wall time without research data transfer or additional OpenAQ requests. Both new panels produced 10,853 matched horizon cases, with 204 forecasting metric rows and 198 paired point estimates independently checked. [Verification](V92_VERIFICATION.json) · [Source and experiment manifest](V92_ARTIFACT_MANIFEST.json)
