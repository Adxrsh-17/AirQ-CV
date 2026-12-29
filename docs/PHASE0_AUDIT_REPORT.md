# Phase 0 Audit Report (`AIRQ_PLAN_v2.md` Gate)

**Verified By:** [`scripts/audit_phase0.py`](../scripts/audit_phase0.py)  
**Contract:** [`configs/spectral_contract.yaml`](../configs/spectral_contract.yaml)  
**Branch:** `fix/phase0-audit-and-splits`

---

## 1. Security & Credential Audit
* **Tracked `HEAD` Scan (`445` files):** **PASS (`0` live secrets found on `HEAD`).**
* **Git History Check:** Commit `834c562` (*"fix: NaN-safe S2 compositing, valid-observation persistence baseline, remove hardcoded Kaggle key"*) removed an earlier hardcoded Kaggle key from the branch; its ancestor commit remains in git history, alongside previously flagged public Kaggle notebook versions (`v3–6`, `v11` noted in [`LandUse/REPORT.md`](../LandUse/REPORT.md) §5).
* **Mandatory Operator Action:** Manually revoke and rotate the exposed legacy Kaggle key before launching any new Kaggle training runs. New notebooks must read credentials exclusively via Kaggle Secrets / environment variables.

---

## 2. Exact Band Product Levels (`L1C` vs. `L2A`)

Verified against source files on `main`:

| Pipeline / Module | Product Levels Read | Band Mapping & Offsets | Phase 1–2 Suitability |
| :--- | :--- | :--- | :--- |
| `dataset.py` / `make_cache.py` (Legacy `AirQ-CV`) | **L2A only** (GEE `S2_SR_HARMONIZED`, ~600 m `R=8`) | 9 reflectances (`B2, B3, B4, B5, B6, B7, B8, B11, B12`) + `NDVI, NDBI, NDMI`. **Missing `B1` (443 nm), `B9`, and `B10`.** | **Unsuitable** for direct $\text{NO}_2$ absorption or 20 m worldwide transfer. |
| [`LandUse/scripts/s2_bands13_extract.py`](../LandUse/scripts/s2_bands13_extract.py) | **L2A (12 bands) + L1C (3 bands)** | L2A `B1..B9, B8A, B11, B12` + L1C `T1 (B01), T9 (B09), T10 (B10)` from GCP `MSIL1C`. Subtracts `1000` DN BOA offset when `processing_baseline >= 4.00` (unless `boa_offset_applied=True`). | **Compliant** (note: reads both L2A and L1C at ~343 m). |
| [`LandUse/scripts/world_extract.py`](../LandUse/scripts/world_extract.py) | **L2A (12 bands) + L1C (3 bands)** + MODIS | Same `WB = L2 + ["T1", "T9", "T10"]` (`15` S2 channels, `320 x 320` pixels over ~110 km tile) + MODIS `Emis_29/31/32` (`8.6/11/12 µm`, 8-day). | **Compliant**, except single-date images only; L1C `T1` still lacks a clean reference image contrast inside `SpectralNet`. |
| [`LandUse/scripts/spectral_net.py`](../LandUse/scripts/spectral_net.py) | Consumes `world_extract.py` `15`-band stack + MODIS | `LAND = [2..8, 10, 11]` (`B3..B12`, no blue); `BLUE = [0, 1, 12]` (`L2A B1, B2` + `L1C T1`). | Single-date only (`single_date_without_reference_contrast = true`); **MODIS restricted to separate $\text{SO}_2$ ablation only** under [`configs/spectral_contract.yaml`](../configs/spectral_contract.yaml). |
| [`LandUse/scripts/s2_no2_plume2.py`](../LandUse/scripts/s2_no2_plume2.py) | **Raw L1C `B01–B04`** (single dates) | Separates $\text{NO}_2$ dip (`B01 > B02`) from smooth haze across `B1–B4`. | **Reference physics for Phase 1–2 plume branch** (requires wind-free inference adaptation in Phase 2). |

---

## 3. $\text{SO}_2$ Zero-Inflation Trace

Tracing Sentinel-5P columns across export, cache, and audit CSVs:
1. **GEE Export Bug (`s2_s5p_data_collection_Multi_orbital_tracks_for_fullTN*.ipynb`):** Calls `.median().unmask(0.0).max(0.0)`, clamping all negative DOAS retrievals and missing cells to `0.0`.
2. **Legacy Cache Dropping (`make_cache.py --zero_is_invalid 1`):** Discards all `x <= 0`, eliminating noisy negative retrievals near zero and inflating $\text{SO}_2$ means upward.
3. **Observed Impact in [`check_s5p_by_year.csv`](../LandUse/results/results_v15/landuse_v15/check_s5p_by_year.csv):**
   * Across **2019–2026**, `neg_frac = 0.0` across all gases and **`SO2 zero_frac = 0.485–0.540` (~50% zeros)**.
   * In addition, `SO2 p50` halves between 2024 (`1.10e-4`) and 2025 (`5.19e-5`), proving a processing discontinuity in that legacy export.
4. **Enforced Phase 0 Rule:** All new S5P extraction (`s2_bands13_extract.py`, `world_extract.py` via AWS `meeo-s5p` L2 COGs, `qa >= 0.50`) and [`configs/spectral_contract.yaml`](../configs/spectral_contract.yaml) set **`zero_is_invalid: false`** and **`preserve_negative_retrievals: true`** (masking only NaNs / unphysical outlier floors `< -0.005 mol/m²`).

---

## 4. Benchmark Reconciliation (`v12` / `v15` / `v16` / `v18` vs. Status PDF)

All apparent numerical discrepancies flagged in `AIRQ_PLAN_v2.md` §0 (#7) & §2 trace cleanly to cell filtering (sea cells removed in `v16`) and model family (`lgbm` vs `s2_all` vs `edn`/`ens`):

### A. Cross-Validation $\text{NO}_2$ Nowcast (`Tamil Nadu + Neighbours`, Spatial Block CV)
| Artifact | Cell Mask | Model | 22 km $R^2$ | 44 km $R^2$ | 88 km $R^2$ | Notes |
|---|---|---|---:|---:|---:|---|
| [`results_v14/landuse_v12/summary_blocks.csv`](../LandUse/results/results_v14/landuse_v12/summary_blocks.csv) | `10,145` cells (**includes 2,475 sea/outside cells**) | `lgbm_s2` | `0.813` | `0.774` | `0.732` | Explains `0.73–0.81` in `v1` plan |
| [`results_v14/landuse_v12/summary_blocks.csv`](../LandUse/results/results_v14/landuse_v12/summary_blocks.csv) | `10,145` cells | `geo_knn` | `0.805` | `0.756` | `0.676` | Inflated by smooth sea cells |
| [`results_v16/landuse_v16/blockcv.csv`](../LandUse/results/results_v16/landuse_v16/blockcv.csv) | **`7,666` land cells** (2,479 water dropped) | `lgbm_all` | **`0.760`** | **`0.741`** | **`0.630`** | Exact match to PDF **`0.63–0.76`** |
| [`results_v16/landuse_v16/blockcv.csv`](../LandUse/results/results_v16/landuse_v16/blockcv.csv) | **`7,666` land cells** | `geo_knn` | **`0.680`** | **`0.688`** | **`0.523`** | Exact match to PDF **`0.52–0.69`** |

### B. Out-of-State Transfer to Unseen Karnataka (`gap >= 20 km`, $\text{NO}_2$)
| Artifact | Sample Size | Model | $R^2$ | `geo_knn` $R^2$ | Explanation of `v1` Plan vs. PDF |
|---|---:|---|---:|---:|---|
| [`results_v15/landuse_v15/outofstate_results.csv`](../LandUse/results/results_v15/landuse_v15/outofstate_results.csv) | `1,003` | `s2_all` | **`0.314`** | `-0.308` | `v1` plan starting figure (`0.31`) |
| [`results_v16/landuse_v16/outofstate.csv`](../LandUse/results/results_v16/landuse_v16/outofstate.csv) | `1,059` | `lgbm_all` | **`0.229`** | `-0.332` | PDF starting figure (`0.23`) |
| [`results_v18/landuse_v18/transfer.csv`](../LandUse/results/results_v18/landuse_v18/transfer.csv) | `1,059` | `edn` / `ens` | **`0.424` / `0.382`** | `-0.332` | Shared upper figure (`0.42`) |

---

## 5. Locked Splits, Crutch Guard & Baselines Implemented (`phase0/`)

* **Splits ([`phase0/splits.py`](../phase0/splits.py)):**
  * 5 country-level folds (`make_country_folds`) placing **`IND` (including Tamil Nadu)** strictly in locked `test_fold = 0`.
  * `250 km` exclusion buffer (`spatial_buffer_mask`) around locked test & validation tiles so border tiles never enter training.
  * Strict forward temporal split (`<= 2024-12-31` dev vs. `>= 2025-01-01` test).
  * Runtime input guard (`assert_no_crutch_features`) rejecting coordinates, place IDs, climatology, weather/ERA5, or S5P history.
* **Baselines & Evaluation Protocol ([`phase0/baselines.py`](../phase0/baselines.py), [`phase0/eval_protocol.py`](../phase0/eval_protocol.py)):**
  * `SeasonOnlyBaseline`, `LatDoyBaseline` (non-deliverable diagnostic), `LocationOnlyBaseline` (within-region diagnostic), `WrongDayControl`, and `LightGBMBandsBaseline` across horizons `[0, 5, 15, 30, 60, 120]` days.
  * Paired MSE skill & $\Delta R^2$ vs. `season_only` with **95% tile-block bootstrap CIs** (`beats_season_95ci` gate).

---

## 6. Retired Prior F3 Plant Results (Unapproved WRI Supervision)
* Earlier Kaggle plant runs reporting `AP = 0.0157` (`runs/kaggle_gpu_output`, `PlantHead` GPU run) and `AP = 0.0116` (`runs/kaggle_output_v3`, `PlantHead` CPU run) trained `PlantHead` directly on WRI power-plant labels (`P >= 500 MW`).
* **Status:** **INVALID — trained on unapproved WRI labels.** WRI masks are restricted to offline evaluation only; F3 (`PlantHead` / `PlantPatchCNN`) is marked **`BLOCKED` pending guide approval**.
