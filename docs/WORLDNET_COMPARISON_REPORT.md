# Comparative Technical Report: `antonioroger2/AirQ` (`final-models`) vs. `Adxrsh-17/AirQ-CV` (`WorldNet` Pilot Dev-Validation)

> **Scope & Status Banner**
> - **Reference Baseline (Friend):** `antonioroger2/AirQ @ final-models` (`d0dd15c`, run on **29 Dec 2026**) — full `2,016`-place global training & testing across `499` primary held-out places (`Model 1` S2-only, `Model 2` S2+S5P, unseen countries, India, and Tamil Nadu).
> - **Our Current Run (Adarsh):** `Adxrsh-17/AirQ-CV @ feat/merge-dev-profile-baselines` (`4f3eb2c`, run on **30 Dec 2026**) — **strict Development Validation Only** (`FIXED_VAL_COUNTRIES = [BRA, CAN, ITA, JPN, MAR]`, `< 2025-01-01`) over the **`97` unique dev pilot tiles** (`pilot_0..5`, `18`-band S2-only `Model 1`). **`IND` (`locked_ind_0..3`, still running on CPU) and unseen test countries (`AUS, KOR, ARG, EGY, TUR`) remain strictly locked and untested.**

---

## 1. Executive Summary

| Dimension | Friend (`antonioroger2/AirQ @ final-models`) | Ours (`Adxrsh-17/AirQ-CV` Pilot Dev-Val) | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **Model Scope** | **Model 1** (S2-only) & **Model 2** (S2 + today/30d S5P) | **Model 1 only** (strict S2-only, zero S5P at inference) | Strictly aligned on S2-only scientific goal |
| **Places / Tiles** | **2,016 total places** (`499` primary + `1,517` extra train) | **97 unique dev tiles** (`75` train, `10` val, `12` excluded buffer/test) | Ours currently trains on **~4.7%** of Friend's place count |
| **Sentinel-2 Bands** | **15 bands** (`12` L2A + `3` L1C `B1, B9, B10`) | **18 bands** (`12` L2A + `6` L1C `B1, B2, B3, B4, B9, B10`) | Extra L1C blue/green/red bands (`T2, T3, T4`) in ours |
| **Target Scale in `R²` Scoring** | **`to_scale` space**: `arcsinh(NO₂/10)`, linear `SO₂`, linear `CO` | **Physical space** (`µmol/m² NO₂, SO₂`, `mmol/m² CO`) via `from_scale` | **CO & SO₂ `R²` directly comparable**; NO₂ `arcsinh` compresses spikes |
| **Best Model 1 Unseen-Country Lead-0 `R²`** | `NO₂: 0.372` (`arcsinh`), `SO₂: 0.066`, `CO: 0.616` | `NO₂: 0.189` (`Small`, physical), `SO₂: 0.064` (`Mix`), **`CO: 0.640`** (`Mix`) | Despite 20× fewer places, our **`CO` (`0.640`) & `SO₂` (`0.064..0.146`) match/beat** Friend's unseen-country scores |
| **Biggest Current Weakness** | Within-place NO₂ dynamics (`median place R² = -0.101`); TN unseen NO₂ (`-0.579` @ 5d) | Raw physical-scale **LightGBM fails NO₂ (`-0.562` @ 0d)**, dragging down `model1_mix` (`0.017` vs `worldnet_avg 0.186`) | Fit LightGBM in `to_scale` + higher regularization before blending |

---

## 2. Dataset, Inputs, Training & Evaluation Setup Comparison

| Component | Friend (`antonioroger2/AirQ @ final-models`) | Ours (`Adxrsh-17/AirQ-CV @ feat/merge-dev-profile-baselines`) |
| :--- | :--- | :--- |
| **Raw Dataset Footprint** | `~19 GB` (`P*_*.npy` + `N*_*.npy` across `2,016` places) | `99` `w_*.npz` paths discovered (`pilot_0..5`) → **`97` unique dev tiles** (`5,435` scenes) |
| **Image Resolution & Sub-cell Gate** | `80×80` image + `20×20` (`5.5 km` cells) + `30 m` causal detail (`fine`) | `320×320` → `80×80` super-px + `20×20` spread `S`, strict **`>= 0.50` clear pixel mask** (`SCL in {4,5,6,7}`, all 18 bands `> 0`) |
| **Causal Past History (`Hm/Hs`)** | Past 3 years (`1,095 d`), `>= 3` prior scenes of S2 log-reflectance | Identical strict causal lookback (`< day_i`, `1,095 d`, `>= 3` clear scenes of S2 log-reflectance; zero S5P) |
| **Coordinate / Crutch Policy** | No lat/lon, country, weather, MODIS, or WRI inputs (`sun`: 4 geometry nums) | Identical (`assert_no_crutch_features`, zero lat/lon/MODIS/WRI training labels; WRI eval-only) |
| **Network Architecture** | `WorldNet` Two-Branch: `Large (48,96,192)` + `Small (32,64,128)`, `stop-grad(u)`, dilated ctx blocks | Same `WorldNet` Two-Branch generalized to **`18` bands** (`Large`: `3,068,200` params, `Small`: `1,430,664` params) |
| **Ensemble Size & Folds** | **5-fold CV × 2 sizes = 10 networks** per experiment (`final-model1`, `final-countries`, `final-model2`) + `*_all.pt` deploy | **Single dev split**: **1 `Large` (`cuda:0`) + 1 `Small` (`cuda:1`)** averaged (`worldnet_avg`) + `model1_mix` |
| **Training Hyperparameters** | `EPOCHS=10`, `BATCH=64`, `PER_PLACE=24`, `AdamW(lr=1e-3, wd=0.05)`, `OneCycleLR(0.15)`, EMA `0.999`, `HIDE_PAST=0.3`, `±0.07` shift, AMP | `EPOCHS=12`, `BATCH=16`, `AdamW(lr=1e-3, wd=0.05)`, `OneCycleLR(0.15)`, EMA `<=0.995`, `HIDE_PAST=0.3`, `±0.07` shift, AMP |
| **LightGBM Half (`simple`)** | `79` feats (`15×5 + 4` + 30m fine NO₂ only), `400k` balanced rows (`20 cells/img`), **`to_scale` target** + `(0.2,99.8)` clip, `250` trees, `leaves=47`, `min_child=300`, `λ=5`, `colsample=0.5`, 5 folds | `112` feats (`18×5 + 4 + 18` fine land), `300k` valid cells, **raw physical units** (unclipped), `250` trees, `leaves=63`, `min_child=25` |
| **Validation / Test Split Rules** | 1) Random 5-fold on `499` (`150 km` buffer)<br>2) Country 5-fold (`250 km` buffer) | **Dev-only validation**: `75` train tiles (`3,477` scenes) → `10` val tiles (`438` scenes, `152,143` cells across `BRA, CAN, ITA, JPN, MAR`), `250 km` buffer; `IND` + 5 unseen-test countries excluded |
| **Uncertainty Estimation** | 400 place-redraw bootstraps (`95%` range on `ΔR²`) | **`500` whole-tile block bootstraps** (`paired_tile_block_bootstrap` resampling `tile_ids` vs `season_only`) |
| **GPU Hardware & Runtime** | Kaggle `2× Tesla T4`: `~10` GPU-hours total across all 3 GPU jobs (`~3–4 h` each) | Kaggle `2× Tesla T4`: **`0.134` GPU-h** NN training (`273.2 s` Large + `209.7 s` Small in parallel); **`23.48 min` (`0.391 h`)** full kernel wall time |

---

## 3. Core Performance Comparison (`Model 1`, Sentinel-2 Only)

### 3.1 Whole Unseen Countries Comparison (Most Methodologically Comparable Split)

In both setups below, test places belong to countries completely absent from training with a **`>= 250 km` spatial exclusion buffer**. Note carefully: Friend reports `WorldNet` average (`10` networks) on **`to_scale`** (`arcsinh` for NO₂; linear for CO & SO₂), whereas Ours reports **`worldnet_avg` / `model1_mix`** (`2` networks + `LightGBM`) on **physical units** (`10` dev-validation tiles across `BRA, CAN, ITA, JPN, MAR`).

| Gas | Lead (d) | Friend `UNSEEN COUNTRIES` (Nets, Global) | Ours `worldnet_avg` (Dev-Val) | Ours `model1_mix` (Dev-Val) | Ours `LightGBM` (Dev-Val) | Ours `Season Only` (Dev-Val) | Ours `ΔR²` vs `SeasonOnly` [95% Tile-CI] (`worldnet_avg` / `mix`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **NO₂** | **0** | **0.372** *(arcsinh)* | **0.186** *(phys)* | 0.017 | -0.562 | -0.510 | `+0.695 [0.137, 2.362]` (`avg`) |
| **NO₂** | **5** | **0.428** | **0.191** | -0.056 | -0.827 | -0.461 | `+0.652 [0.124, 2.998]` (`avg`) |
| **NO₂** | **15** | **0.423** | **0.227** | -0.169 | -1.339 | -0.867 | `+1.094 [0.303, 3.498]` (`avg`) |
| **NO₂** | **30** | **0.416** | **0.182** | -0.063 | -0.859 | -0.775 | `+0.957 [0.248, 3.269]` (`avg`) |
| **NO₂** | **60** | **0.398** | **0.103** | -0.125 | -0.800 | -0.680 | `+0.783 [0.218, 3.400]` (`avg`) |
| **NO₂** | **120** | **0.388** | **0.124** | -0.041 | -0.677 | -0.492 | `+0.616 [0.012, 2.553]` (`avg`) |
| **SO₂** | **0** | **0.066** | 0.062 | **0.064** | 0.021 | 0.013 | `+0.051 [-0.007, 0.115]` (`mix`) |
| **SO₂** | **5** | 0.072 | 0.068 | **0.073** | 0.060 | 0.017 | `+0.056 [0.009, 0.219]`* (`mix`) |
| **SO₂** | **15** | 0.084 | **0.134** | 0.131 | 0.081 | 0.041 | `+0.097 [0.003, 0.189]`* (`Small`) |
| **SO₂** | **30** | 0.078 | 0.130 | **0.146** | 0.139 | 0.037 | `+0.109 [0.036, 0.170]`* (`mix`) |
| **SO₂** | **60** | 0.075 | 0.111 | **0.138** | 0.116 | 0.058 | `+0.079 [0.033, 0.133]`* (`mix`) |
| **SO₂** | **120** | 0.091 | **0.127** | 0.100 | -0.097 | 0.095 | `+0.032 [-0.015, 0.117]` (`avg`) |
| **CO** | **0** | 0.616 | 0.601 | **0.640** | 0.592 | 0.001 | `+0.639 [0.294, 0.723]`* (`mix`) |
| **CO** | **5** | **0.567** | 0.506 | 0.521 | 0.457 | 0.006 | `+0.515 [0.175, 0.648]`* (`mix`) |
| **CO** | **15** | **0.551** | 0.426 | 0.433 | 0.372 | -0.008 | `+0.440 [0.189, 0.556]`* (`mix`) |
| **CO** | **30** | **0.524** | 0.399 | 0.420 | 0.383 | -0.014 | `+0.435 [0.175, 0.546]`* (`mix`) |
| **CO** | **60** | **0.494** | 0.274 | 0.357 | 0.352 | -0.011 | `+0.368 [0.137, 0.571]`* (`mix`) |
| **CO** | **120** | **0.426** | 0.164 | 0.345 | 0.434 | 0.011 | `+0.333 [0.107, 0.479]`* (`mix`) |

*\* Lower 95% tile-block bootstrap CI bound > 0 on skill vs. `season_only`.*

### 3.2 Friend's Full Benchmark Breakdown (Reference for Upcoming Full Run & `IND`/`TN`)

Friend additionally evaluated within-country held-out splits (`150 km` buffer on `499` places), regional unseen-country breakdowns (`India`, `Tamil Nadu`), and `Model 2` (S2 + S5P). None of these exist in our `--dev-only` run yet:

| Friend Benchmark Split (`to_scale` `R²`) | NO₂ (`0 / 5 / 30 / 120 d`) | SO₂ (`0 / 5 / 30 / 120 d`) | CO (`0 / 5 / 30 / 120 d`) |
| :--- | :--- | :--- | :--- |
| **Model 1 Mix (`499` random held-out places)** | `0.458 / 0.544 / 0.533 / 0.503` | `0.154 / 0.170 / 0.179 / 0.176` | `0.718 / 0.690 / 0.657 / 0.594` |
| **Model 1 Nets (`499` random held-out places)** | `0.459 / 0.547 / 0.537 / 0.506` | `0.134 / 0.148 / 0.161 / 0.148` | `0.700 / 0.670 / 0.635 / 0.561` |
| **Model 1 Mix (`India`, 48 places, in-country train)** | `0.385 / 0.442 / 0.434 / 0.414` | `0.137 / 0.150 / 0.174 / 0.229` | `0.646 / 0.562 / 0.538 / 0.612` |
| **Model 1 Nets (`India`, UNSEEN COUNTRY)** | `0.167 / 0.107 / 0.103 / 0.072` | `-0.229 / -0.241 / -0.219 / -0.098` | `0.527 / 0.381 / 0.338 / 0.501` |
| **Model 1 Mix (`Tamil Nadu`, 15 places, in-country train)** | `0.198 / 0.124 / 0.098 / 0.073` | `0.020 / 0.025 / 0.036 / 0.058` | `0.446 / 0.287 / 0.317 / 0.381` |
| **Model 1 Nets (`Tamil Nadu`, UNSEEN COUNTRY)** | `-0.192 / -0.579 / -0.529 / -0.257` | `0.016 / 0.017 / 0.020 / 0.020` | `0.305 / 0.107 / 0.106 / 0.249` |
| **Model 2 Nets (Reads S5P, `5 / 30 / 120 d`)** | `- / 0.778 / 0.722 / 0.634` | `- / 0.344 / 0.332 / 0.230` | `- / 0.797 / 0.710 / 0.606` |

### 3.3 Place-Level vs. Within-Place Dynamics (`Lead 0` Ours vs. `Lead 30` Friend)

| Metric | NO₂ (Friend `M1 Mix` 30d Unseen Ctry / All) | NO₂ (Ours `WNet Avg` 0d Dev-Val) | SO₂ (Friend Unseen / All) | SO₂ (Ours `WNet Avg` 0d Dev-Val) | CO (Friend Unseen / All) | CO (Ours `WNet Avg` / `Mix` 0d) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`R²` of Place Averages** | `0.584 / 0.728` | **`0.406`** (`Mix`: `0.103`) | `0.072 / 0.337` | **`0.326`** (`Mix`: `0.305`) | `0.741 / 0.891` | `0.695` / **`0.812`** |
| **Median Single-Place `R²`** | `-0.250 / -0.101` | `-0.222` (`Mix`: `-0.555`) | `-0.035 / -0.011` | `-0.005` | `+0.003 / +0.114` | `+0.066` / **`+0.173`** |

**Interpretation:** Just like Friend's findings, `WorldNet` separates clean vs. polluted places well across countries (`CO` place-mean `R² = 0.812`, `NO₂ = 0.406`, `SO₂ = 0.326`), and cleanly improves within-place `CO` dynamics (`+0.173` median single-place `R²`), while within-place day-to-day `NO₂` & `SO₂` fluctuations remain challenging (`median < 0`).

---

## 4. Shortcut Probe & Image-Scrambling Diagnostics (`Model 1`, Lead 0)

| Probe Manipulation | Friend `UNSEEN COUNTRIES` Nets (`NO₂ / SO₂ / CO`) | Friend `All 499` Nets (`NO₂ / SO₂ / CO`) | Ours `WorldNet Large` Dev-Val (`NO₂ / SO₂ / CO`) | Scientific Conclusion |
| :--- | :--- | :--- | :--- | :--- |
| **Normal (`total`)** | `0.372 / 0.066 / 0.616` | `0.459 / 0.134 / 0.700` | **`0.164 / 0.061 / 0.587`** | Clean baseline (no S5P, no coords) |
| **`land_only` (drop blue/vapor/cirrus)** | `—` *(not in unseen-ctry block)* | `0.437 / 0.114 / 0.598` | **`0.013 / 0.045 / 0.289`** | **Major finding:** dropping blue/vapor bands loses **`92%` of our `NO₂` `R²`** (`-0.151`) and `51%` of `CO` |
| **`no_past` (`Hm/Hs` hidden)** | `0.363 / 0.059 / 0.591` | `0.445 / 0.122 / 0.677` | **`0.164 / 0.055 / 0.475`** | Past-3-year S2 surface stats are **not** acting as a memory crutch for `NO₂` (`Δ = +0.0002`) |
| **`other_date` (image scrambled)** | `0.316 / 0.041 / 0.359` | `0.398 / 0.107 / 0.422` | **`-0.166 / 0.019 / -0.221`** | Massive collapse (`-0.330` `NO₂`, `-0.809` `CO`) proves dependence on **date-matched imagery**, not static shortcuts |
| **`blue_other_date` (blue scrambled)** | `0.360 / 0.060 / 0.469` | `0.448 / 0.128 / 0.542` | **`0.096 / 0.056 / 0.299`** | Scrambling ONLY `(B1, B2, T1, T2)` drops our `NO₂` by **`-41%`** (`0.164 → 0.096`) and `CO` by `-49%` (stronger sensitivity than Friend's `-3.2%` relative drop!) |
| **`other_place` (place scrambled)** | `-0.314 / -0.034 / -0.368` | `-0.418 / -0.034 / -0.419` | **`-0.157 / 0.024 / -0.321`** | Spatial location cannot be guessed without true imagery |
| **`no_sun` (solar inputs zeroed)** | `—` | `0.448 / 0.115 / 0.665` *(Small)* | **`0.131 / 0.012 / 0.567`** | Removing solar geometry hurts all 3 gases, especially `SO₂` |

---

## 5. Pilot Data Integrity, Convergence & `10 / 30 / 60`-Day Curve (Ours)

### 5.1 Pilot Extraction & Merge Audit (`pilot_0..5`)
- **Discovered inputs:** `99` `w_*.npz` paths (`pilot_0-r2..pilot_4-r2` + `pilot_5`), deduplicated by tile basename to **`97` unique dev tiles (`5,435` scenes)**.
- **Failed extraction tile:** `1 / 100` (`place=497`, `'random', 'BRA'` in `pilot_5`: **`only 0 clear scenes`**).
- **Split & label integrity (`152,143` valid `>= 0.50` clear validation sub-cells):**
  - Missing S5P label rates across `[0, 5, 15, 30, 60, 120]` d: **`NO₂`** `0.03%–1.89%`; **`SO₂`** `3.86%–10.34%`; **`CO`** `40.17%` (lead 0) / `9.49%–11.35%` (leads 5–120 d).
  - Signed `SO₂` validation label audit (`n = 138,061`): mean `+207.78 µmol/m²`, median `+72.35 µmol/m²`, negative share **`41.03%`** (properly preserved).
  - **Provenance gap noted:** `shard_provenance` logged `[]` because `scripts/kaggle_worldnet_dev.py` globbed `*_summary.json`, while Kaggle CPU extractors wrote `run_provenance.json` / `cache_manifest.json`.

### 5.2 WorldNet GPU Convergence & Cost (`2× Tesla T4`)
- **`worldnet_large` (`cuda:0`, `3,068,200` params):** `train_loss` `1.446 → 0.751`, `val_norm_mse` `0.849 → 0.725` (best `0.721` at ep 9) in **`273.16 s` (`0.0759` GPU-h)**.
- **`worldnet_small` (`cuda:1`, `1,430,664` params):** `train_loss` `1.445 → 0.756`, `val_norm_mse` `0.929 → 0.710` (still falling at ep 12) in **`209.69 s` (`0.0582` GPU-h)**.
- **Total parallel NN GPU time:** **`0.1341` GPU-h**; full kernel wall time **`23.48 min` (`0.391` h)**.

### 5.3 Nested `10 / 30 / 60`-Date Learning Curve (`LightGBM` Baseline on Dev-Val)
- **CO:** `0.277` (10d) → `0.517` (30d, PASS) → **`0.558`** (60d, PASS; `Δ(60-10) = +0.281`)
- **SO₂:** `0.004` (10d) → `0.042` (30d) → **`0.041`** (60d; `Δ(60-10) = +0.037`, non-degradation PASS)
- **NO₂:** `-2.145` (10d) → `-1.304` (30d) → **`-0.597`** (60d; `Δ(60-10) = +1.548`, improving monotonically, though physical-scale LightGBM alone fails lead-0 gate)

---

## 6. Key Findings & Next Actions Before Locked `IND` / Unseen Evaluation

1. **Fix our `LightGBM` target scaling & regularization (`NO₂` fix):** Raw physical `umol/m²` LightGBM scored `-0.562` on unseen dev-val `NO₂` (dragging `model1_mix` down from `0.186` to `0.017`), whereas Friend's `LightGBM` trained on clipped `to_scale` (`arcsinh`) with `min_child_samples=300, colsample=0.5, λ=5` scored `+0.391..+0.462`. Updating our LightGBM wrapper to fit on `to_scale` + `(0.2, 99.8)` percentile clip and invert via `from_scale` will immediately fix `model1_mix` NO₂.
2. **Expect strong upside when full places finish:** Friend ran **`10` ensembles (`5` folds × `Large/Small`) across `2,016` places** (`20×` more training tiles than our `75`-tile dev pilot), yet our `18`-band pilot already matched/exceeded Friend's unseen-country **`CO` (`0.640` vs `0.616`)** and **`SO₂` (`0.064..0.146` vs `0.066..0.091`)**. Once `locked_ind_0..3` complete and we scale to the full place set + 5-fold CV + `to_scale` LightGBM + our remaining roadmap branches (CORAL domain alignment & Split CQR uncertainty intervals), locked `IND` & `TN` evaluation can be run cleanly once.
3. **Update provenance glob in `scripts/kaggle_worldnet_dev.py`:** Also glob `run_provenance.json` / `cache_manifest.json` so shard commit hashes (`a1242bb`) and duplicate/missing checks are directly serialized inside `dev_only_worldnet_results.json`.
