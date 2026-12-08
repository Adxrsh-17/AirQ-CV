# AirQ-Astra V9.1 · forecast errors and value of new information

In the fresh French surface NO₂ experiment, adding the 07:00 and 08:00 UTC readings to a fixed 09:00 issue lowered six-hour MSE by 3.09% in spring and 4.38% in autumn 2023. Both effects missed the preregistered practical threshold and their five-day simultaneous intervals crossed zero. On the previously evaluated 2025 panel, a nondeployable 14:00 local reading cut six-hour MSE by 86.60% and 68.72%. Same-hour regional peer averages showed no comparable advantage. The results support investigation of local concentration changes between issue and verification. They do not establish a way to forecast those changes six hours ahead.

## Why V9.0 lowered MAE and raised MSE

Seven French monitors contributed 189 July and 201 August cases, across 29 dates per month. Errors are predictions minus observations. Each family's strata below add independently to the same pooled candidate-minus-Regional-Ridge MSE delta. Families overlap, so contributions across families cannot be added.

| Descriptive diagnostic | July 2025 | August 2025 |
| --- | ---: | ---: |
| Candidate-minus-control MAE, µg/m³ | −0.124 | −0.188 |
| Cases with smaller absolute error | 56.6% | 64.2% |
| Candidate-minus-control MSE, (µg/m³)² | +0.137 | +0.638 |
| Five cases with largest positive squared-error increments | +0.818 | +2.324 |
| All remaining cases | −0.681 | −1.686 |
| FR21038 contribution to pooled MSE delta | +0.538 | +1.403 |
| At or above training station P90 | +0.748 on 3 cases | +2.400 on 7 cases |
| Below training station P90 | −0.611 on 186 cases | −1.761 on 194 cases |

At FR21038 the average underprediction worsened from −0.83 to −1.42 µg/m³ in July and from −2.87 to −4.02 in August. Above training P90 the candidate underpredicted by 29.04 and 27.27 µg/m³, against 28.28 and 25.94 for Regional Ridge. Five August peaks followed below-P90 06:00 readings and contributed +2.052 (µg/m³)² to the pooled delta. These are high-after-latest cases. The delayed history cannot establish the onset instant. Ten high cases across two months are too few for an independent episode model or reliable subgroup transfer claim. Removing the few bad cases would give a different estimate and would misrepresent the matched panel.

The squared-error identity separates the mean cross-term between the control residual and the correction from the mean squared correction. July had −0.268 + 0.405 and August had −0.022 + 0.660 (µg/m³)². The correction had some directionally useful variation in July, plus enough extra magnitude to erase the gain. An orthogonal bias → station → date partition explains the August MSE increase almost entirely by increased global bias (+0.206) and station offsets (+0.435). The small date and residual changes contribute −0.003 and +0.0003. In July station offsets improved by −0.150, while the remainder grew by +0.257. Station/date components describe errors after verification. They cannot identify instrument noise, emissions, transport or chemistry.

When 06:00 NO₂ exceeded the 03:00 reading, that stratum contributed +0.515 and +0.846 to the pooled MSE delta. Other cases contributed −0.378 and −0.208. Both months also had excess error on weekdays and lower squared error on weekends, with related strata sharing cases. The fresh and exposed panels distinguish clocks and ages through measured timestamps, while historical availability remains assumed. Two summer months do not identify a seasonal cycle. No matched transport or chemistry-analysis field was available on the 2025 panel. These associations are consistent with missed rapid changes. They do not identify traffic, breeze reversal, vertical mixing or sensor timing as the cause. [Exact conditional partitions](V91_NO2_ATTRIBUTION.csv) · [Orthogonal components](V91_NO2_MSE_COMPONENTS.csv) · [Tail summary](V91_NO2_TAIL_SUMMARY.json)

## Information value on the exposed 2025 panel

The diagnosis refit each fixed Ridge family in the original training period and used the same 387 case-complete exposed rows for all arms. Three of 390 original cases lacked one of the additional observations. The model and target are held fixed. The 07:00–08:00 arm is an assumed one-hour delivery scenario. The local 14:00 observation is five hours after issue. The leave-target-out 15:00 peer observation is concurrent with the target. No future value entered the separate fresh experiment.

| Added inputs to same six-hour reference | July RMSE / MSE skill | August RMSE / MSE skill |
| --- | ---: | ---: |
| Regional Ridge at nominal three-hour latency | 5.087 / 0% | 6.168 / 0% |
| Preissue local 07:00 and 08:00 | 5.062 / +0.97% | 6.177 / −0.29% |
| Those histories plus local future 14:00 | 1.862 / +86.60% | 3.449 / +68.72% |
| Those histories plus future same-zone peer mean | 5.144 / −2.28% | 6.204 / −1.17% |
| Both future inputs | 1.871 / +86.48% | 3.460 / +68.52% |

RMSE is µg/m³. Against the faster assumed history, the lone local 14:00 reading removed a further 86.47% and 68.81% of MSE. The 50,000-draw 5-day simultaneous lower bounds were +25.99% and +47.42%, and the corresponding peer intervals crossed zero in both months. The unbounded standardized-deviation interval can exceed 100% at the upper endpoint, as recorded in the numerical output. The physical skill scale stops at 100%. These are capacity-fixed diagnostic gains from a nearly verifying observation. They cannot bound the best possible six-hour forecast. The concurrent peer is a generic area mean, with no independent determination of upwind position or background. Its failure cannot rule out truly colocated or transport-aligned predictors. [Information-value metrics](V91_DIAGNOSTIC_METRICS.csv) · [Block uncertainty](V91_DIAGNOSTIC_UNCERTAINTY.csv)

The older UK PM₂.₅ experiment found +32.1% MSE skill from target-hour peer measurements at six hours and +2.7% from observed terminal-hour weather on its own matched subset. The exposed French V8.2 NO₂ MOS diagnostic found case-selection oracle gains of 47–64%, while adding a unit concurrent peer residual worsened errors by 38–46%. Low boundary-layer and wet strata in the issued-weather comparison lost skill against history in both seasons. These results use different reference models and populations. They cannot be added or subtracted to infer the value of weather, chemistry or transport in Chennai. No compatible future chemistry-analysis series was cached on the fresh or exposed French panels. V6.7's GEOS-CF attempt recovered a metadata/two-bin check, with no usable annual analysis series. A new chemistry oracle requires that independent matched information. [V6.7 weather and peers](../AIRQ_ASTRA_V6_7_PREDICTABILITY_20261202/V67_PREDICTABILITY_DECOMPOSITION.md) · [V8.2 measured decomposition](../AIRQ_ASTRA_V8_2_PREDICTABILITY_20261205/V82_ERROR_DECOMPOSITION.csv) · [Issued weather diagnostics](../AIRQ_ASTRA_V8_2_PREDICTABILITY_20261205/V82_NO2_REGIME_DIAGNOSTICS.csv)

## Fresh French six-hour forecasts

The sealed design fit once on 2,446 matched 2022 cases. It held 2023 spring and autumn out chronologically and used no V9.0 rows for fitting or scores. The two models use the same station and peer inputs except for the two additional local hours. All seven verified EEA sites passed the scheduled support gates. Measurements remain signed and expressed in µg/m³. The assessment concerns terminal hourly means.

| Panel and arm | Cases / dates | MAE | RMSE | Pooled R² | Temporal-anomaly R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spring Regional Ridge, 06:00 cutoff | 602 / 89 | 3.872 | 7.094 | 0.305 | 0.020 |
| Spring 07:00–08:00 added | 602 / 89 | 3.689 | 6.984 | 0.326 | 0.053 |
| Autumn Regional Ridge, 06:00 cutoff | 579 / 89 | 4.379 | 6.815 | 0.360 | 0.208 |
| Autumn 07:00–08:00 added | 579 / 89 | 4.247 | 6.664 | 0.388 | 0.244 |

Five-day paired simultaneous MSE skill intervals were [−0.012%, +6.18%] and [−0.434%, +9.20%]. Each fold had 29, 17 and 8 nominal nonoverlapping blocks across the 3-, 5- and 10-day designs. Point skill improved in both zones in each fold. The model failed the joint 5% threshold and positive lower-bound conditions. The archive verifies what was measured by the hour. It provides no evidence that these readings were accessible by the 09:00 issues, and no matching issued chemistry control was available for this 2023 experiment. The results do not justify replacing the strongest control or redistributing warning functions. Next priority is qualified short-lead forecasts under actual receipt clocks and independent local emission/ventilation predictors for the time after issue. [Fresh protocol](V91_FRESH_DELAY_PROTOCOL.json) · [Forecast metrics](V91_FRESH_METRICS.csv) · [Paired uncertainty](V91_FRESH_UNCERTAINTY.csv)

## Chennai native-kernel and cohort feasibility

Both pinned HDF5 datasets store float32 kernels in 1 × 1,391 × 150 × 9 chunks with shuffle, DEFLATE and Fletcher32. Reading three pixels still requires decoding the shared complete compressed chunks and verifying the checksum. Skipping the compressed stream tail would bypass that integrity check. The local audit searched every combination of three pressure-qualified pixels and deducted SHA-256-verified cached ranges. No kernel bytes from either selected set were already present.

| Original orbit | Complete pressure candidates | Exact missing kernel bytes / GETs | Remaining cap | Extra over remaining cap |
| --- | ---: | ---: | ---: | ---: |
| 30048, 1 August | 10 | 18,674,092 / 2 | 9,509,632 | 9,164,460 |
| 30956, 4 October | 6 | 18,145,669 / 2 | 9,116,416 | 9,029,253 |

Exact object ranges reduce the estimated block-aligned transfer by 666,831 bytes and leave both original gates failed. The proposal registers exactly four body GETs and 36,819,761 new bytes, conditional on an exact-span cache or verified sparse overlay and stable native object identity, with zero retries. S3 returns individual contiguous ranges. The native file decoder can use exact chunk data. Public resampled products have not established equivalence to these native kernels. No additional satellite acquisition occurred. [Exact cost and ranges](V91_NATIVE_KERNEL_EXACT_COST.json) · [Unexecuted four-GET proposal](V91_NATIVE_KERNEL_SUPPLEMENT_PROPOSAL.json) · [S3 GetObject range support](https://docs.aws.amazon.com/AmazonS3/latest/API/API_GetObject.html) · [HDF5 chunk API](https://api.h5py.org/h5d.html)

The two completed physical dates remain separate from forecasting. Excluding six pilot dates, catalogue polygons admit 178 first-half and 180 second-half geometric possibilities, with 162 and 180 nominal earlier catalogue matches within 20 days. Median candidate history age is about nine days and zero locally compatible original-vintage histories were verified at issue. Illustratively, 72 cycles using the sampled late-year kernel layouts require 1.31–1.34 GB of kernel ranges plus about 81 MB of profile payloads, before metadata screening, rejected origins, validation precision and usable causal history. Candidate-date support and true date-level yield are unresolved. Observational lineage and effective chronological support remain gating even if the proposed two operators complete. No column accuracy was measured. [V9.0 measured cohort inventory](../AIRQ_ASTRA_V9_0_PREDICTIVE_EVIDENCE_20261207/V90_COLUMN_COHORT_FEASIBILITY.json)

## Pollutant-specific direction

The research matrix ranks point RMSE only **within** each archived source, pollutant, target, horizon and comparison panel. Selection there is descriptive and does not supersede a preregistered control or promotion decision. The long table preserves MAE, RMSE, pooled and temporal-anomaly R², skill and its original comparator, uncertainty type, sample support, missing variables and next experiment. It keeps hourly surface measurements, daily windows and satellite columns distinct. Blank values indicate unavailable evidence. The strongest next tests are these.

- **NO₂.** For short surface forecasts, test genuinely issue-stamped local states and source/ventilation data against Regional Ridge and CAMS MOS on the same panel. The new 3–4% point gains give a realistic latency-only reference. Peak errors concentrated at one station despite improved ordinary cases. Use distinct temporal and spatial generalization gates. Column forecast work remains an operator and history feasibility task.
- **CO.** At six hours, regional raw surface-model global bias accounted for 62.6% of spring MSE, while an additional common-date component reached 46.9% in autumn. Obtain a true issue-available upwind baseline and test regional-background versus local anomaly corrections independently. Preserve the separate V5.2 column interval failures.
- **SO₂.** The measured local surface contrast was several times regional CAMS's. Preserve industrial suspension pending independently qualified source, transport and upwind observations. The May native column operator does not establish a surface or multiseason model.
- **PM₂.₅.** Predictive history is established in UK development. Short-lead errors and event reliability warrant a receipt-time-aware, short-horizon comparison with independent episode labels. V6.7's target-time peer signal cannot be used operationally and V7.4's Chennai cadence concern remains. Keep the frozen February 2027 candidates unchanged.
- **PM₁₀ and O₃.** Preserve small external-forecast comparisons as descriptive measurement support. Establish a multi-season paired baseline with qualified station history before treating additional chemical or meteorological information as transferable. Neither has an independently qualified prediction improvement here.

[Within-panel research matrix](V91_POLLUTANT_RESEARCH_MATRIX.csv) · [Complete numerical evidence and provenance](V91_POLLUTANT_EVIDENCE.csv)

## Arumbakkam predictor receipts

The 17:30:40 IST snapshot had 24 closed slots, 21 successful closed slots and one successful receipt in the just-issued slot. The 23 actual GETs included one metadata request. There were 24 total reservations and 313 remained for 311 unissued slots. Slots 0 and 1 were still missing, and slot 12 consumed a reservation without HTTP. All retained value-file hashes matched. The store held 173,491 bytes. The collector had 60 distinct admissible quarter-hours. All 316 repeated looks at the same interval had equal reported values. Thirty-four of 58 adjacent quarters were equal and three of 14 complete clock hours had four equal values. Repetition is compatible with several source behaviors and supplies no proof of independent quarter-hour measurement cadence.

First capture had a median age of 127.6 minutes and no capture by 60 minutes. At the actual scheduled issue timestamp, 22 of 25 issues had some previously received observation, with median age 142.5 minutes. Zero, 19 and 22 of those 22 issues had an observation at most 1, 3 or 6 hours old, respectively. The median effective measurement-end-to-target spans were 3 h 22.5 min, 5 h 22.5 min and 8 h 22.5 min. These spans quantify the ageing penalty under the fixed schedule. They are not verified publication latency or prediction skill at any lead. Short-lead models need an explicit stale-state fallback. The December predictor-only collection remains unscored and no additional OpenAQ request was issued. [Aggregate clock and lineage audit](V91_COLLECTOR.json)
