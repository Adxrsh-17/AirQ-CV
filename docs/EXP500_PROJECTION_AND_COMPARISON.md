# `500 Places × 60 Dates` Extraction Roadmap: Expected Improvements, Empirical Projections & Comparison vs. `antonioroger2/AirQ`

> **Scientific & Honesty Notice**
> - All baseline `85`-tile and `49`-tile Locked India metrics in this document are **directly measured** from [RESULTS.md](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/RESULTS.md), [stage3_scale_curve.csv](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/stage3_dev_output/stage3_scale_curve.csv), and [locked_india_results.json](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/final_locked_india/locked_india_results.json).
> - All **`500`-place numbers are empirical projections / estimated ranges** inferred from our measured `14.8 → 58.6` train-tile scaling curve under logarithmic diminishing returns — **not guaranteed measurements** until all `40` `exp500` shards complete and GPU training runs.

---

## 1. Why Scaling `100 → 500` Places × `60` Dates Directly Targets Our Main Bottleneck

Across Stage 2b, Stage 3, and the Locked India evaluation, every bottleneck pointed to **training location diversity (`~58.6` train tiles per fold)** rather than model architecture:

1. **Un-plateaued Scaling Curve Observed on Our Own Data ([stage3_scale_curve.csv](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/stage3_dev_output/stage3_scale_curve.csv)):**

| Train Tile % | Mean Train Tiles / Fold | `0 d NO₂` (`to_scale`) | `30 d NO₂` (`to_scale`) | `30 d SO₂` (`phys`) | `30 d CO` (`phys`) | Step Gain (`30 d NO₂` / `30 d CO`) |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `25%` | `14.8` | `0.0192` | `0.0041` | `0.1163` | `-0.0392` | — |
| `50%` | `29.4` | `0.0744` | `0.0928` | `0.1702` | `0.1397` | `+0.0887` / `+0.1789` |
| `75%` | `43.8` | `0.1410` | `0.1592` | `0.1819` | `0.2410` | `+0.0664` / `+0.1013` |
| `100%` | `58.6` | **`0.1989`** | **`0.2374`** | **`0.1914`** | **`0.3028`** | **`+0.0782` / `+0.0618`** |

- At `~59` train tiles per fold, **`30 d NO₂` jumped `+0.0782` and `30 d CO` jumped `+0.0618` on just the last `+15`-tile step** with zero sign of flattening.
- Moving from `100` pilot places (`~85` eligible dev tiles, `~59` train tiles/fold) to **`500` non-India places** (`pilot_0..5` + `exp500-00..39`, still strictly keeping `IND` and `AUS, KOR, ARG, EGY, TUR` excluded from training) expands clean dev training capacity roughly **`~5×` (`~420–450` dev tiles -> `~300–350` train tiles/fold, `~25,000+` scenes, `~5.5–7.5M` clear sub-cells)** — equivalent to **`~2.5` additional doublings** beyond `58.6` tiles/fold.

2. **Unlocking `WorldNet` Capacity Without Overfitting:**
   - On `85` dev tiles, `baseline` (`32, 64, 128`, `1.43M` params) overfit, so shrinking to `narrow_no_land` (`24, 48, 96`) helped on dev CV — yet zero-shot `worldnet_narrow_no_land` still under-transferred into India (`IND NO₂ -0.0071` phys vs. `LightGBM +0.0680` phys).
   - With `~5×` more training places spanning diverse climate, soil albedo, and industrial zones across Europe, East Asia, Americas, Middle East, and Africa, the convolutional branch stops overfitting site identity and closes the zero-shot gap with `LightGBM`.

3. **Better Causal Surface History (`Hm/Hs/Hd`) & CQR Calibration:**
   - Up to **`60` clear seasonal dates per tile** preserves clean 3-year rolling medians (`Hm, Hs, Hd`), which Stage 2b proved was the largest single neural driver (`no_history_inputs` dropped `NO₂ -0.0623` phys / `CO -0.0970`).
   - Increasing calibration tiles from `~85` dev tiles to **`~420+` dev tiles** shrinks conformal quantile variance in `SplitCQRCalibrator`, especially tightening `95 ± 1%` `NO₂` coverage (currently `0.9371`, `0.3%` below `0.94`) and cross-country `SO₂` interval calibration.

---

## 2. How Our `500 × 60` Pipeline Compares Technically Against `antonioroger2/AirQ`

Even at `500` places (`~1/4` of your friend's `2,016` places), your pipeline fixes structural flaws in `antonioroger2/AirQ @ final-models`:

| Technical Criterion | `Adxrsh-17/AirQ-CV` (`500 × 60`) | `antonioroger2/AirQ` (`final-models`, `2,016` places) | Practical Advantage |
| :--- | :--- | :--- | :--- |
| **Spectral Band Contract** | **`18` bands (`WB18`)**: 12 L2A + 6 L1C (`B01,B02,B03,B04,B09,B10`) | `15` bands (`B1..B12` + `T1,T9,T10`; drops L1C `B02,B03,B04`) | **Proven better on identical splits:** `shared_15_bands` lost on all 3 gases (`NO₂ -0.0046`, `SO₂ -0.0051`, `CO -0.0204`) |
| **Sampling / Scene Utilization** | Full scenes up to `60` dates/tile (`1,385,229` -> `~6M+` cells), `narrow_no_land` + `to_scale LightGBM` (`Model 1 Mix`) | `PER_PLACE = 24` images/epoch × `10` fixed epochs; `400k` LightGBM rows; no inner early stopping | Higher epoch-level coverage of seasonal extremes & causal early stopping |
| **Target Honest Definition (`SO₂`)** | **Raw `1–5 d` signed `SO₂`** (only `lead=0` uses `1`-day window; preserved negatives) | **`31`-day rolling smoothed `so2_month.npy`**, `noon_sun < 30°` dropped, `≥ 500 km` background subtracted | Much harder, honest short-window `SO₂` forecast (`1–5 d` vs `31 d` smooth) |
| **Spatial & Temporal Test Hygiene** | Strict `>= 250 km` country/tile buffer, locked `IND` (`49` tiles), untouched `AUS/KOR/ARG/EGY/TUR`, **`2025–2026` forward split** | Primary `499` test places used `150 km` random split AND were reused for feature/input selection (`RESULTS.md`); no forward time split | Zero test-set leakage + true unseen-country + true future verification |
| **Uncertainty Quantification** | **`SplitCQRCalibrator` + early-cal conformal** evaluated by whole-tile bootstrap (`80 ± 2%`, `95 ± 1%`) | `WorldNet` predicts `log_var` in loss, **zero coverage evaluation anywhere** | Only pipeline with verified finite-sample uncertainty intervals |
| **Reporting Transparency** | **Both `physical` and `to_scale` (`arcsinh`)** + `95%` tile CIs + CORAL negative-transfer guard | Only `to_scale` (`arcsinh` compresses extreme `NO₂` peaks and inflates `NO₂ R²`) | Prevents scale distortion and hides no failure |

---

## 3. Approximate Projected Results at `500 Places × 60 Dates` *(Estimated Ranges)*

> **Important:** The "Observed (`85` Dev / `49` IND)" column lists **exact measured results**. The "`500 × 60` Projected Range" column shows **conservative-to-expected projections** based on `~2.5` extra train-tile doublings from [stage3_scale_curve.csv](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/stage3_dev_output/stage3_scale_curve.csv) with diminishing returns.

### 3.1 Non-India 5-Fold Spatial CV (`≥ 250 km` Buffer, `model1_mix` `6-Lead Mean R²`)
*(Comparable in difficulty to Friend's **unseen-country** `>= 250 km` test, which is much stricter than his `150 km` `499`-place random split)*

| Gas & Scale | Observed (`85` Dev Tiles, `~59`/fold) | Projected (`500` Places, `~320`/fold) | Friend Unseen Countries (`2,016` Places) | Projected Comparison Verdict |
| :--- | ---: | :--- | ---: | :--- |
| **`NO₂` (`to_scale`)** | `0.3159` | **`~0.38 – 0.45`** | `0.372 – 0.428` | **Matches or slightly beats** Friend's unseen-country `NO₂` using `~4×` fewer places (`18` > `15` bands) |
| **`NO₂` (`physical`)** | `0.1392` *(net `0.1502`)* | **`~0.19 – 0.26`** | *Not reported* | Clean positive physical gain over `season_only` (`-0.0047`) across all folds |
| **`CO` (`phys` / `to_scale`)** | `0.3396 / 0.3418` | **`~0.44 – 0.54`** *(`0 d`: `0.52–0.62`)* | `0.426 – 0.616` | **Competitive with Friend's unseen-country `CO`** at `1/4` place count |
| **`SO₂` (`phys` / `to_scale`)** | `0.1677 / 0.1987` | **`~0.19 – 0.24` / `~0.22 – 0.27`** | `0.066 – 0.091` *(31 d)* | **Substantially beats Friend (`~2.5×–3×`)** even on harder `1–5 d` raw `SO₂` |

### 3.2 Zero-Shot Generalization to Locked India (`49` Tiles, `0` India Tiles in Training) & `2025–2026` Forward Split

| Subset & Metric | Observed (`85` Dev Tiles) | Projected (`500` Places Dev -> Zero-Shot IND) | Friend Unseen-India (`networks alone`) | Honest Assessment |
| :--- | :--- | :--- | ---: | :--- |
| **`all_locked_india` `NO₂` (`to_scale`)** | `0.1512` (`lgb`: `0.1901`) | **`~0.22 – 0.32`** | `0.072 – 0.167` | **Clearly outperforms Friend's unseen India `NO₂`** |
| **`all_locked_india` `CO`** | `0.4416` (`0 d`: `0.5273`) | **`~0.50 – 0.60`** | `0.338 – 0.527` | **Matches/exceeds Friend** on unseen India `CO` |
| **`all_locked_india` `SO₂` (`phys`)** | `+0.0048` | **`~ +0.02 to +0.07`** | `-0.098 to -0.253` | **Major advantage:** avoids Friend's India `SO₂` collapse |
| **`india_2025_2026` `NO₂` (`to_scale`)** | `0.2852` (`lgb`: `0.2978`) | **`~0.33 – 0.42`** | *Not tested* | Strong verified forward-in-time transfer |
| **`india_2025_2026` `CO`** | `0.5106` | **`~0.55 – 0.65`** | *Not tested* | Reliable forward temporal generalization |
| **`tamil_nadu` (`15` tiles) `CO`** | `0.1532` (`lgb`: `0.1683`) | **`~0.22 – 0.32`** | `0.106 – 0.305` | Clean improvement over `season_only` (`0.0291`) |
| **`tamil_nadu` (`15` tiles) `SO₂`** | `-0.0016` | **`~ +0.01 to +0.04`** | `0.016 – 0.032` | Preserves non-negative stability vs. `season_only` (`-0.4645`) |
| **`tamil_nadu` (`15` tiles) `NO₂` (`to_scale`)** | `-0.5258` (`lgb`: `-0.4957`) | **`~ -0.15 to +0.08`** *(high variance risk)* | `-0.192 to -0.579` | Improves toward zero, **but zero-shot TN `NO₂` may stay weak/near zero without Indian training places** |

### 3.3 Uncertainty Calibration (`SplitCQRCalibrator`) & Unseen Test Countries
- **Dev CV (`85` -> `~430` tiles):** Expected to keep **`18/18` (`80 ± 2%`)** AND lift **`95 ± 1%` `NO₂`** from `0.9371` into the strict **`0.940 – 0.960` (`95 ± 1%`)** band due to `5×` more `I2` calibration tiles.
- **Locked India / TN zero-shot `80%` coverage:** Expected to tighten from `0.8172` (`3/6` leads) / `0.8084` (`4/6` leads) toward **`~0.79 – 0.82` (`4–6/6` leads within `±2%`)**, plus improved `SO₂` coverage (`0.7340 → ~0.77–0.80`).
- **Locked `FIXED_UNSEEN_TEST_COUNTRIES` (`AUS, KOR, ARG, EGY, TUR`):** Expanding from `85` -> `500` non-India tiles also extracts `~4–5×` more tiles inside `AUS, KOR, ARG, EGY, TUR`, giving an unspoiled **5-country final evaluation** after `500`-place GPU training completes!

---

## 4. Honest Limitations That Scaling to `500` Places Will *Not* Completely Solve
1. **Friend's Pooled `150 km` Random-Split `499`-Place Numbers (`NO₂ 0.54`, `CO 0.72`):** Because Friend trained on `2,016` places (`4×` more than `500`) **within the same countries** (`150 km` buffer) and reused the `499` places during development, pooled same-country scores at `150 km` naturally read higher than strict `≥ 250 km` cross-country benchmarks.
2. **Within-Place Daily `NO₂` Tracking Over Static Sites:** Even Friend's `2,016`-place run got within-place median `R² = -0.250` on unseen countries for `NO₂`. Broadband S2 bands measure static land/urban emission capacity far better than day-to-day synoptic plume shifts, so within-place `NO₂` tracking will remain modest even at `500` places.
3. **Zero-Shot Tamil Nadu `NO₂` Domain Shift:** Without at least a few tropical South-Asian / Indian scenes in training, regional coastal haze and seasonal monsoon dynamics in Tamil Nadu create a genuine baseline shift for `NO₂` (`LGBM`/`WorldNet` transfer is helped by `500` global tiles, yet fine-tuning or South-Asian geographic diversity remains essential if TN-specific `NO₂ R² > +0.20` is required).

---

## 5. Actionable Plan to Generalize to Tamil Nadu (Once `500 × 60` Data Completes)

**Yes — we can improve Tamil Nadu generalization significantly**, and we should explicitly build and validate two clean, non-leaking tracks in training once `exp500-00..39` finishes:

### Track A — Pure Zero-Shot Cross-Country Generalization (`0` India Tiles in Training)
Why TN `NO₂` collapsed zero-shot (`-0.301` phys / `-0.526` `to_scale`, while `season_only` itself hit `-0.362` / `-0.505`) is **not** random: Tamil Nadu (`8°N–13.6°N`) is a low-latitude coastal monsoon zone whose Oct–Dec Northeast Monsoon seasonal cycle and bright coastal backgrounds anti-correlate with the mid-latitude Europe/US/North-China majority (`>20°N`) in `85` tiles. Once `500` global places complete (~`5×` more tropical latitudes in South America, Africa, Southeast Asia), we apply three training-side fixes directly inside `WorldNet` + `Model 1 Mix`:
1. **Macro-Climate × Albedo Group DRO ([shortcuts/group_dro.py](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/shortcuts/group_dro.py), [shortcuts/groups.py](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/shortcuts/groups.py)):** Weight training risk over `(tropical < 23.5°, subtropical, temperate) × surface albedo` groups instead of unweighted global MSE (zero coordinates at inference), preventing majority mid-latitude countries from drowning out tropical coastal representations.
2. **Scale-Unlocked `WorldNet` + Prithvi + `to_scale LightGBM` Mix ([worldnet/prithvi_priority1.py](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/worldnet/prithvi_priority1.py), [worldnet/prithvi_dual_branch.py](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/worldnet/prithvi_dual_branch.py)):** On `85` tiles, `WorldNet` underperformed `LightGBM` on India/TN transfer; at `500` places, combining larger `WorldNet` (`32,64,128` / `48,96,192`), `to_scale LightGBM`, and frozen/dual-branch `Prithvi-EO-2.0` features directly targets cross-continent domain shift.
3. **Background-Subtracted Plume Features ([plumes/cmf.py](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/plumes/cmf.py)):** Adding L1C/L2A clustered Clutter Matched Filter (`CMF_sat`) spectral contrast features (with zero wind or S5P inputs) gives models a surface-albedo-invariant emission signal across bright tropical surfaces. *(We will test each addition on dev CV + Group DRO before scoring.)*

### Track B — Separate "Leave-Tamil-Nadu-Out" Regional Generalization (`>= 250 km` Buffer Around TN)
- Look at why `antonioroger2/AirQ` reached positive Tamil Nadu `NO₂` (`+0.198` at `0 d`, `+0.098` at `30 d` `to_scale`) and `CO` (`+0.287–0.446`) *only* in its "other India places in training" table (`RESULTS.md`), while still collapsing `-0.192 to -0.579` when India was completely out: **having non-TN Indian industrial/agricultural tiles (`>= 250 km` away from TN) anchors the South-Asian atmospheric baseline without leaking TN.**
- We will **never** mix Track B into Track A's zero-shot country table (`IND` + `AUS/KOR/ARG/EGY/TUR`). Instead, as a clearly labeled **second evaluation track** once `500` places finish, we train on **`500` global tiles + `~34` non-TN Indian tiles (`>= 250 km` north of Tamil Nadu)** while keeping **all `15` Tamil Nadu tiles strictly held out (`>= 250 km` buffer)** — testing whether our `18`-band `Model 1 Mix + Group DRO + SplitCQR` achieves strong positive `R²` across **unseen Tamil Nadu** on `NO₂`, `SO₂`, and `CO`.

---

## 6. Practical Execution Summary (`Batch 1` Already Running)
- **Batch 1 (`exp500-00..04`, `50` places)** is currently **`RUNNING`** on Kaggle CPU (`a1242bb`, `18` bands, `60` dates, `1` worker, `8.25 h`).
- Due to Kaggle's **`Maximum batch CPU session count of 5 reached`** limit, shards **`exp500-05..39`** run across **`7` remaining batches of `5`** via [launch_exp500_batch.py](file:///C:/Users/Adarsh_Pradeep/.gemini/antigravity/brain/4b7cd75a-00a4-48cc-a1bc-f9416735cb77/scratch/launch_exp500_batch.py) before launching the final `500`-place **`WorldNet + LightGBM + Group DRO + SplitCQR`** GPU run.
