# Comparative Technical Audit: `antonioroger2/AirQ` (`final-models`) vs. `Adxrsh-17/AirQ-CV` (`Step 0` & `Step 1` Dev-Validation)

> **Scientific Validity Notice (Revised Comparison)**
> - Cross-dataset `R²` values between `antonioroger2/AirQ @ final-models` (`2,016` places) and our `97`-tile pilot **are NOT directly comparable** and must **NOT** be cited as "matching or beating" across runs.
> - Only models evaluated on the **exact same places, exact same dates, exact same target labels, and exact same mathematical scale** constitute a valid head-to-head comparison.
> - All numbers for `Adxrsh-17/AirQ-CV` below are **Development Validation Only**. `IND` (`locked_ind_0..3`, still running on Kaggle CPU) and `FIXED_UNSEEN_TEST_COUNTRIES` (`AUS, KOR, ARG, EGY, TUR`) remain completely untouched.

---

## 1. Why the Earlier Cross-Run "Match/Beat" Claim Was Invalid (4 Proven Confounders)

Inspection of `FETCH_HEAD` (`antonioroger2/AirQ @ final-models`) alongside our Step 1 CPU audit (`step1_cpu_results.json`) proves four concrete structural differences between the two evaluations:

1. **Sample & Subset Mismatch (`10` vs. `85` vs. `499` Places):**
   - Our Step 0 GPU run evaluated only **`10` dev-validation tiles** (`BRA, CAN, ITA, JPN, MAR`), whereas Friend evaluated **`499` global held-out places** (and larger unseen-country CV folds) trained on `~20×` more places (`2,016`).
   - Direct proof of small-sample sensitivity inside our own data: our earlier `LightGBM` `CO` Lead-0 score dropped from **`0.592`** (`10` val tiles) to **`0.289`** across all **`85`** clean dev tiles in Step 1 (`5`-fold `250 km` CV).
2. **Different `NO₂` Scoring Scale (`physical` vs. `to_scale` `arcsinh`):**
   - Friend scored **all** models (`score.py`) in **`to_scale`** space (`NO₂ = arcsinh(NO₂/10)`, linear `SO₂ = SO₂/150`, linear `CO = (CO - 32)/10`), which compresses extreme urban/plume `NO₂` spikes.
   - Direct proof on identical `85` dev tiles (`1,354,928` cells, Step 1 LightGBM Lead 0): switching only the scoring metric shifts `NO₂ R²` from **`+0.067` (`physical µmol/m²`)** to **`+0.199` (`to_scale arcsinh`)** (and at Lead 30: **`+0.144 → +0.237`**).
3. **Different `SO₂` Target Labels (`collect/so2.py` vs. Raw `w_*.npz`):**
   - **Friend (`so2_month.npy`):** Drops scenes where `noon_sun < 30°`, subtracts a daily latitude-weighted clean-air background computed from non-neighbor places (`>= 500 km`, removing global/Nov-2024 S5P product bias), and averages over a **31-day rolling causal forward window** (`[lead - 15 .. lead + 15]`, min `5` days).
   - **Ours (`w_*.npz`):** Uses raw signed TROPOMI `SO₂` over **`1`-day (`lead 0`) / `5`-day (`leads 5..120`)** windows with **no** `< 30°` sun filter and **no** clean-air background subtraction (validation mean `+207.78 µmol/m²`, `41.03%` negative). Thus, Friend's `SO₂ R²` measures skill against a **31-day background-corrected** target, whereas ours measures skill against a **noisy 1–5 day raw** target.
4. **Private Kaggle Artifacts (`403 Forbidden`):**
   - `antonioroger2/airq-world-series` and `antonioroger2/airq-worldnet-final-score` return `403 Forbidden`, so Friend's exact trained `.pt` weights cannot yet be scored on our tiles/labels (nor our models on his `499` places) without Kaggle dataset sharing.

**Path to an Exact Fair Head-to-Head Comparison:**
- Across our exact **same `85` dev tiles (`5`-fold `250 km` CV), same dates, same labels, and same scale**, Step 2 (`WorldNet Small`, awaiting approval) directly tests Friend's **`15` shared bands** against our **`18` bands**, and once running jobs complete (plus optional clean-air `SO₂` parity evaluation if replicated strictly on non-test labels), all comparisons will share identical splits, dates, labels, and scale.

---

## 2. Training & Dataset Setup Comparison

| Component | Friend (`antonioroger2/AirQ @ final-models`) | Ours (`Adxrsh-17/AirQ-CV @ feat/merge-dev-profile-baselines`) |
| :--- | :--- | :--- |
| **Repo & Run Date** | `antonioroger2/AirQ @ d0dd15c` (29 Dec 2026) | `Adxrsh-17/AirQ-CV @ 1f77939` (30 Dec 2026) |
| **Scope** | Global train (`2,016` places: `499` random + `1,520` extra CSV rows), `Model 1` (S2-only) + `Model 2` (S2+S5P) | **Dev-Validation Only**: `99` shard `.npz` → `97` unique dev tiles (`85` eligible for `5`-fold CV, `12` excluded unseen/buffer), `Model 1` S2-only |
| **Spectral Bands** | `15` (`12` L2A + `3` L1C `B1, B9, B10`) | `18` (`12` L2A + `6` L1C `B1, B2, B3, B4, B9, B10`) |
| **`SO₂` Label Target** | `so2_month.npy`: `noon_sun >= 30°`, daily latitude background subtracted, **31-day rolling window** | `w_*.npz`: raw signed `SO₂`, **`1`-day (lead 0) / `5`-day (5..120 d)** window |
| **`NO₂ / CO` Missingness (Dev Pool)** | Uses `150/250 km` CV over `19 GB` daily `.npy` | `CO` missing **`36.49%` (`lead 0`, 1-day)** vs **`8.33%–9.77%` (`5..120 d`, 5-day)**; `NO₂` **`2.29%` (`0d`) → `0.15%–0.42%`** |
| **LightGBM Half** | `to_scale` + `(0.2, 99.8)` clip, `leaves=47, min_child=300, λ=5`, `79` feats, `5` folds | **Step 1 fixed:** identical `to_scale` + `(0.2, 99.8)` clip, `leaves=47, min_child=300, λ=5`, `112` feats, **`5` folds (`85` tiles, `250 km` buffer)** |
| **NN Ensemble & Folds** | `5` folds × (`Large` + `Small`) = `10` nets (`EPOCHS=10, BATCH=64`), `~10` GPU-h | Step 0: `1 Large + 1 Small` (`10` val tiles, `0.134` GPU-h)<br>Step 2 *(pending approval)*: `WorldNet Small` `6` ablations × `5` folds (`<=30` ep) |
| **Test Holdout Hygiene** | Same `499` places used to choose inputs (`RESULTS.md` caveat) | **`IND` (`locked_ind_0..3`) & `[AUS, KOR, ARG, EGY, TUR]` completely untouched** |

---

## 3. Side-by-Side Same-Cohort Results vs. Reference Values (Strictly Non-Comparable Across Different Place Sets/Labels)

### 3.1 Our Fixed 5-Fold `85`-Tile Step 1 Results (`LightGBM to_scale`, `250 km` Buffer, Dev-Val)

These results evaluate **both** `physical` (`µmol/m²`, `mmol/m²`) and `to_scale` (`arcsinh` `NO₂`, linear `SO₂/CO`) on the **exact same `85` tiles (`1,385,229` OOF sub-cells)** with whole-tile block bootstrap CIs (`n_boot = 500`):

| Gas | Lead (d) | Ours `Physical` `R²` (`SeasonOnly → LGBM`) | Ours `Physical ΔR²` [95% Tile-CI] | Ours `to_scale` `R²` (`SeasonOnly → LGBM`) | Ours `to_scale ΔR²` [95% Tile-CI] | Reference Only *(Not Same Places/Labels)*: Friend `LGBM` (`499` random `to_scale`) |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| **NO₂** | **0** | `-0.006 → +0.067` | `+0.073 [+0.046, +0.159]` | `-0.257 → +0.199` | `+0.456 [+0.286, +0.670]` | *`0.391` (499 random places, `to_scale`)* |
| **NO₂** | **5** | `-0.007 → +0.136` | `+0.143 [+0.077, +0.220]` | `-0.232 → +0.233` | `+0.466 [+0.290, +0.699]` | *`0.462`* |
| **NO₂** | **15** | `-0.003 → +0.130` | `+0.133 [+0.067, +0.206]` | `-0.216 → +0.226` | `+0.442 [+0.275, +0.665]` | *`0.455`* |
| **NO₂** | **30** | `-0.002 → +0.144` | `+0.147 [+0.084, +0.227]` | `-0.198 → +0.237` | `+0.435 [+0.273, +0.644]` | *`0.450`* |
| **NO₂** | **60** | `-0.006 → +0.075` | `+0.081 [+0.017, +0.234]` | `-0.253 → +0.187` | `+0.441 [+0.264, +0.662]` | *`0.435`* |
| **NO₂** | **120** | `-0.004 → +0.118` | `+0.122 [+0.072, +0.187]` | `-0.198 → +0.211` | `+0.409 [+0.279, +0.587]` | *`0.426`* |
| **SO₂** | **0** | `+0.015 → +0.107` | `+0.092 [+0.066, +0.119]` | `+0.011 → +0.105` | `+0.095 [+0.067, +0.124]` | *`0.141` (`31d bg-sub SO₂`)* |
| **SO₂** | **5** | `+0.021 → +0.160` | `+0.139 [+0.079, +0.206]` | `+0.027 → +0.223` | `+0.196 [+0.150, +0.244]` | *`0.157`* |
| **SO₂** | **30** | `+0.029 → +0.171` | `+0.142 [+0.113, +0.175]` | `+0.028 → +0.191` | `+0.163 [+0.120, +0.206]` | *`0.160`* |
| **SO₂** | **60** | `+0.050 → +0.203` | `+0.153 [+0.119, +0.186]` | `+0.049 → +0.219` | `+0.170 [+0.125, +0.217]` | *`0.161`* |
| **SO₂** | **120** | `+0.063 → +0.196` | `+0.133 [+0.097, +0.170]` | `+0.071 → +0.230` | `+0.159 [+0.107, +0.214]` | *`0.170`* |
| **CO** | **0** | `-0.008 → +0.289` | `+0.298 [+0.054, +0.448]` | `-0.008 → +0.291` | `+0.299 [+0.055, +0.450]` | *`0.668` (499 random places)* |
| **CO** | **30** | `-0.004 → +0.298` | `+0.302 [+0.195, +0.381]` | `-0.004 → +0.303` | `+0.307 [+0.204, +0.382]` | *`0.607`* |
| **CO** | **60** | `+0.005 → +0.330` | `+0.325 [+0.235, +0.399]` | `+0.005 → +0.330` | `+0.325 [+0.235, +0.399]` | *`0.586`* |
| **CO** | **120** | `+0.006 → +0.278` | `+0.272 [+0.162, +0.355]` | `+0.006 → +0.278` | `+0.272 [+0.162, +0.355]` | *`0.551`* |

### 3.2 Step 0 `10`-Tile `WorldNet` Pilot Run vs. Friend Reference (`WorldNet`, Different Scales/Places/Labels)

*(Kept purely as a historical `10`-tile pipeline check — NOT comparable to Friend's `499`-place / `UNSEEN COUNTRIES` runs until Step 2 runs on the `5`-fold `85`-tile dev split.)*

- **Ours (`10` val tiles, `physical` units, Lead 0):** `worldnet_large` `[NO₂ 0.164, SO₂ 0.061, CO 0.587]`, `worldnet_small` `[0.189, 0.061, 0.604]`, `worldnet_avg` `[0.186, 0.062, 0.601]`, raw-target `lightgbm` `[-0.562, 0.021, 0.592]` (fixed in Step 1!).
- **Shortcut Probes (`WorldNet Large`, `10` val tiles, Lead 0):** `total` `[0.164 / 0.061 / 0.587]`, `land_only` `[0.013 / 0.045 / 0.289]`, `no_past` `[0.164 / 0.055 / 0.475]`, `other_date` `[-0.166 / 0.019 / -0.221]`, `blue_other_date` `[0.096 / 0.056 / 0.299]`, `other_place` `[-0.157 / 0.024 / -0.321]`, `no_sun` `[0.131 / 0.012 / 0.567]`.

---

## 4. Friend Repository & Data CPU Audit (`runs/friend_repo_audit.json`)

- **Places:** `held_out_random.csv` (`499` unique tiles, `137` countries, `54,155` images, `48 IND`, `14` inside TN bbox; all 5 random folds strictly enforce `> 150 km`, observed min `154.43–156.97 km`) + `new_places.csv` (`1,520` unique tiles, `134` countries, `144 IND`, `4` TN) with **`0` tile overlap** (`2,019 → 2,016` kept after extraction).
- **Extraction & Label Hygiene:** Signed `SO₂` retained; `so2_month.npy` applies sun `< 30°` filter + `500 km` clean-air latitude background subtraction + `31`-day smoothing; `history()` & `s5_maps()` verified causal in `tests/test_honest.py`.
- **Reproducibility / Access Status:** Raw `.npy` arrays (`antonioroger2/airq-world-series`) are private on Kaggle (`403 Forbidden`).

---

## 5. Pending Runs Needed Before Final Same-Label / Same-Place Report

1. **In Progress on Kaggle CPU:** `adarshpradeep17/airq-locked-ind-0..3` (launched `08:37 IST`, still `RUNNING` under 8.25 h budget) — untouched until final locked evaluation.
2. **Step 2 (`airq-step2-small-ablations`, `2× Tesla T4` GPU, awaiting approval):** Runs `WorldNet Small` across the **exact same `85` tiles / `5` fixed `250 km` folds** for all `6` ablations (including **`shared_15_bands` vs. `baseline` (`18` bands)** on the **exact same places, dates, labels, and both `physical` and `to_scale` scales**), estimated at `~2.92` T4 device GPU-hours (`~1.46 h` wall time).
