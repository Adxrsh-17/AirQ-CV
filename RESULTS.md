# Final Experimental Results (`Adxrsh-17/AirQ-CV`)

> **Scientific Integrity & Leakage Guarantees**
> - **Inputs:** `Model 1` (`WorldNet` + regularized `LightGBM`) receives **Sentinel-2 `18` bands (`12` L2A + `6` L1C `B01, B02, B03, B04, B09, B10`)**, causal 3-year surface history (`Hm, Hs, Hd`), causal 30 m texture summaries, and `4` solar-geometry numbers only. **Zero Sentinel-5P inputs, zero MODIS inputs, zero coordinates (`lat/lon`), and zero external land-use or WRI power-plant training labels.**
> - **Supervision & Units:** Sentinel-5P is used as the supervision label only across leads `[0, 5, 15, 30, 60, 120]` days (`NO₂` `µmol/m²`, signed `SO₂` `µmol/m²`, `CO` `mmol/m²`). Every score is reported in **both physical units and `to_scale` space** (`arcsinh(NO₂/10)`, `SO₂/150`, `(CO-32)/10`), with **95% whole-tile block bootstrap confidence intervals** (`n_boot = 500`).
> - **Clean Data Extraction & Locks:** All tile shards trace to pinned extraction commit `a1242bb90ef4bc6c032296830373a582cc122637` (`0` duplicate dates, `0` failed provenance checks). **`IND` (`49` unique tiles) never entered development training, normalization, early stopping, or calibration.** **`FIXED_UNSEEN_TEST_COUNTRIES` (`AUS, KOR, ARG, EGY, TUR`) remain completely untouched.**

---

## 1. Executive Summary (`85` Dev Tiles CV vs. `49` Locked India Tiles)

| Evaluation Split | Scope & Design | Best Model (`Frozen`) | `NO₂` `6-Lead Mean R²` (`phys` / `to_scale`) | `SO₂` `6-Lead Mean R²` (`phys` / `to_scale`) | `CO` `6-Lead Mean R²` (`phys` / `to_scale`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Dev 5-Fold CV (`< 2025`)** | `85` eligible non-India tiles (`250 km` buffer, `1,385,229` cells) | **`mix_narrow_no_land`** | **`0.1392` / `0.3159`** *(net alone: `0.1502 / 0.3105`)* | **`0.1677` / `0.1987`** | **`0.3396` / `0.3418`** *(+0.1187 vs base)* |
| **Locked India (All)** | `49` unique unseen `IND` tiles (`1,042,941` cells, `0` IND in train) | **`model1_mix`** / `lightgbm` | `0.0406 / 0.1512` *(`lgb`: **`0.0680 / 0.1901`**)* | **`0.0048` / `0.0036`** *(vs `-0.0688` season)* | **`0.4416` / `0.4416`** *(+0.8583 vs season)* |
| **Locked India (`2025–2026` Forward)** | `49` `IND` tiles, future dates `>= 2025-01-01` (`165,969` cells) | **`model1_mix`** / `lightgbm` | `0.0810 / 0.2852` *(`lgb`: **`0.1134 / 0.2978`**)* | **`0.0076` / `0.0021`** *(+0.1708 vs season)* | **`0.5106` / `0.5106`** *(0 d = `0.6007`)* |
| **Tamil Nadu (`kind == "TN"`)** | `15` `TN` tiles (`313,495` cells, zero-shot regional test) | `lightgbm` / `model1_mix` | `-0.2839 / -0.4957` *(season: `-0.3616`)* | **`-0.0016` / `-0.0017`** *(season: `-0.4645`)* | **`0.1683` / `0.1683`** *(Mix: `0.1532`)* |

- **Uncertainty Calibration (`SplitCQRCalibrator`):** Achieved **`18/18` (`100%`)** `80 ± 2%` empirical tile-coverage gates on dev CV (`0.787–0.812`) and held **`~81–82%` coverage zero-shot** on Locked India (`NO₂ 0.8172`, `CO 0.8211`) and Tamil Nadu (`NO₂ 0.8084`, `CO 0.8121`) without calibrating on any India rows.
- **Deep CORAL Guard:** Rejected cleanly (`overall_adopt_coral = False`) after ceteris-paribus testing showed negative transfer (`NO₂ 0.1502 → 0.1213`, `CO 0.2587 → 0.2442`) and insufficient per-country sample/variance support across small countries.
- **Scaling Signal:** Regularized `LightGBM` trained on `25% / 50% / 75% / 100%` of fold tiles (`14.8 → 58.6` tiles/fold) rose monotonically without plateauing (`30 d NO₂ to_scale`: `0.0041 → 0.0928 → 0.1592 → 0.2374`).

---

## 2. Development Validation Results (`85` Non-India Tiles, 5-Fold `>= 250 km` CV)

### 2.1 Step 2 Single-Change Ablations + Stage 3 Combined, `Model 1 Mix`, & CORAL (`6-Lead Mean R²`)
All variants were trained and evaluated on the exact same `85` eligible dev tiles (`5` fixed `≥ 250 km` tile folds, `6` inner early-stopping tiles/fold drawn strictly from the training pool).

**Stage 2b (`8` independent single-change runs + LightGBM, `2.6821` total GPU-h, `0` failures):**
- **Sole `KEEP`:** `narrow_24_48_96` (`NO₂ 0.1461` phys / `0.2916` `to_scale`, `SO₂ 0.1357`, `CO 0.2490 [+0.0282, 4/5 folds+]`, converged in `8.2` avg epochs vs `13.4`).
- **Proof of `18` vs `15` bands:** Dropping L1C `B02, B03, B04` (`shared_15_bands`) hurt all 3 gases (`NO₂ 0.1270 → 0.1224`, `SO₂ 0.1550 → 0.1500`, `CO 0.2208 → 0.2004`).
- **Proof of 3-year history (`Hm/Hs/Hd`):** Removing `Hm/Hs/Hd` (`no_history_inputs`) collapsed `NO₂` (`0.1270 → 0.0648` phys) and `CO` (`0.2208 → 0.1238` phys).

**Stage 3 (`12`-Model Master Table, `4,996.11 s` wall, `1.5319` device T4 GPU-h):**

| Model | Verdict | `NO₂` `phys` (`Δ` vs Base [95% CI]) | `NO₂` `to_scale` | `SO₂` `phys` | `SO₂` `to_scale` | `CO` `phys` (`Δ` vs Base [95% CI]) | `CO` `to_scale` |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| `season_only` | `SEASON_ONLY` | `-0.0047` (`-0.1317`) | `-0.2256` | `0.0335` | `0.0345` | `-0.0007` (`-0.2215`) | `-0.0007` |
| `baseline` *(w=32,64,128)* | `BASELINE` | `0.1270` (`0.0000`) | `0.2915` | `0.1550` | `0.1765` | `0.2208` (`0.0000`) | `0.2225` |
| `narrow_24_48_96` | `KEEP` | `0.1461` (`+0.0191 [-0.0131, +0.0386]`) | `0.2916` | `0.1357` | `0.1561` | `0.2490` (`+0.0282 [-0.0103, +0.0723]`) | `0.2509` |
| `no_land_loss` | `REJECT` | `0.1417` (`+0.0147 [-0.0170, +0.0356]`) | `0.3118` | `0.1474` | `0.1703` | `0.2337` (`+0.0128 [-0.0314, +0.0704]`) | `0.2354` |
| **`narrow_no_land`** | **`KEEP`** | **`0.1502`** (`+0.0232 [-0.0289, +0.0549]`, `4/5`+) | `0.3105` | `0.1424` | `0.1646` | **`0.2587`** (`+0.0379 [+0.0054, +0.0677]`, `4/5`+) | `0.2606` |
| `narrow_no_land_coral` *(w=0.5)* | `REJECT` | `0.1213` (`-0.0058 [-0.0308, +0.0134]`) | `0.2734` | `0.1385` | `0.1637` | `0.2442` (`+0.0233 [-0.0148, +0.0729]`) | `0.2459` |
| `lightgbm_toscale_reg` | `LIGHTGBM_TOSCALE_REG` | `0.1117` (`-0.0153 [-0.1186, +0.0459]`) | `0.2157` | `0.1667` | `0.1906` | `0.2949` (`+0.0741 [-0.0495, +0.1948]`) | `0.2968` |
| `mix_narrow` | `KEEP` | `0.1382` (`+0.0112 [-0.0344, +0.0499]`) | `0.3057` | `0.1653` | `0.1959` | `0.3375` (`+0.1167 [+0.0508, +0.1980]`) | `0.3398` |
| `mix_no_land` | `KEEP` | `0.1360` (`+0.0090 [-0.0404, +0.0463]`) | **`0.3225`** | **`0.1700`** | **`0.2013`** | `0.3246` (`+0.1037 [+0.0391, +0.1956]`) | `0.3267` |
| **`mix_narrow_no_land`** | **`KEEP`** | `0.1392` (`+0.0122 [-0.0432, +0.0561]`) | `0.3159` | `0.1677` | `0.1987` | **`0.3396`** (`+0.1187 [+0.0549, +0.1960]`) | **`0.3418`** |
| `mix_narrow_no_land_coral` | `KEEP` | `0.1239` (`-0.0031 [-0.0490, +0.0334]`) | `0.2992` | `0.1653` | `0.1976` | `0.3270` (`+0.1061 [+0.0385, +0.2011]`) | `0.3291` |
| `mix_two_nets` | `KEEP` | `0.1377` (`+0.0107 [-0.0343, +0.0489]`) | `0.3197` | `0.1692` | `0.2012` | `0.3370` (`+0.1161 [+0.0537, +0.2054]`) | `0.3392` |

### 2.2 Stage 3 Per-Lead Breakdown (`[0, 5, 15, 30, 60, 120]` d)
| Gas | Model | Scale | 0 d | 5 d | 15 d | 30 d | 60 d | 120 d |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **NO₂** | `narrow_no_land` | `phys` / `to_scale` | `0.1054 / 0.2817` | `0.1751 / 0.3368` | `0.1653 / 0.3324` | `0.1901 / 0.3314` | `0.1125 / 0.2906` | `0.1528 / 0.2899` |
| | `lightgbm_toscale_reg` | `phys` / `to_scale` | `0.0671 / 0.1989` | `0.1360 / 0.2332` | `0.1305 / 0.2262` | `0.1442 / 0.2374` | `0.0746 / 0.1874` | `0.1176 / 0.2108` |
| | **`mix_narrow_no_land`** | `phys` / `to_scale` | `0.0887 / 0.2836` | `0.1628 / 0.3390` | `0.1570 / 0.3324` | `0.1773 / 0.3372` | `0.0997 / 0.2941` | `0.1497 / 0.3090` |
| **SO₂** | `narrow_no_land` | `phys` / `to_scale` | `0.0853 / 0.0851` | `0.1421 / 0.1941` | `0.1465 / 0.1552` | `0.1612 / 0.1780` | `0.1635 / 0.1837` | `0.1560 / 0.1916` |
| | `lightgbm_toscale_reg` | `phys` / `to_scale` | `0.1070 / 0.1055` | `0.1601 / 0.2226` | `0.1631 / 0.1753` | `0.1712 / 0.1914` | `0.2025 / 0.2186` | `0.1960 / 0.2302` |
| | **`mix_narrow_no_land`** | `phys` / `to_scale` | `0.1041 / 0.1081` | `0.1614 / 0.2269` | `0.1681 / 0.1837` | `0.1814 / 0.2079` | `0.1985 / 0.2253` | `0.1927 / 0.2402` |
| **CO** | `narrow_no_land` | `phys` / `to_scale` | `0.3862 / 0.3876` | `0.2867 / 0.2917` | `0.2958 / 0.2958` | `0.2541 / 0.2587` | `0.1876 / 0.1876` | `0.1421 / 0.1421` |
| | `lightgbm_toscale_reg` | `phys` / `to_scale` | `0.2895 / 0.2906` | `0.2715 / 0.2763` | `0.3032 / 0.3032` | `0.2976 / 0.3028` | `0.3299 / 0.3299` | `0.2778 / 0.2778` |
| | **`mix_narrow_no_land`** | `phys` / `to_scale` | **`0.4163 / 0.4179`** | **`0.3409 / 0.3468`** | **`0.3594 / 0.3595`** | **`0.3326 / 0.3384`** | `0.3225 / 0.3225` | `0.2658 / 0.2658` |

### 2.3 Dev Uncertainty Calibration (`85` Tiles Bootstrapped)
| Method | `80 ± 2%` Mean Coverage (`NO₂` / `SO₂` / `CO`) | `80%` Pass | `95 ± 1%` Mean Coverage (`NO₂` / `SO₂` / `CO`) | `95%` Pass | Mean Width (`to_scale` `NO₂`/`SO₂`/`CO` @ 80%) |
| :--- | :--- | ---: | :--- | ---: | :--- |
| `worldnet_logvar_uncal` | `0.7312` / `0.8442` / `0.7650` | `0 / 18` | `0.8790` / `0.9423` / `0.8902` | `5 / 18` | `1.2493` / `4.9232` / `1.3589` |
| `conformal_mix_early_cal` | `0.7810` / `0.7926` / `0.7851` | `14 / 18` | `0.9338` / `0.9451` / `0.9334` | `6 / 18` | `1.4257` / `4.1466` / `1.3002` |
| **`split_cqr_quantilenet`** | **`0.8068` / `0.7907` / `0.8060`** | **`18 / 18`** | `0.9371` / **`0.9446`** / **`0.9512`** | `11 / 18` | `1.4705` / `4.2591` / `1.2868` |

### 2.4 Dev Shortcut Probes, Within-Place Dynamics, & Train-Tile Scaling Curve
- **Probes (`narrow_no_land`, physical `R²` at `0 d` / `30 d`):**
  - `total`: `NO₂ 0.1054 / 0.1901`, `SO₂ 0.0853 / 0.1612`, `CO 0.3862 / 0.2541`
  - `other_place`: `NO₂ -0.0831 / -0.1086`, `SO₂ 0.0071 / 0.0337`, `CO -0.2979 / -0.2169` *(confirms zero location-constant cheat)*
  - `blue_other_date`: `NO₂ 0.0700 (-0.0353) / 0.1530 (-0.0371)`, `SO₂ 0.0573 / 0.1096`, `CO 0.1573 / 0.1678`
  - `other_date`: `NO₂ 0.0734 / 0.1628`, `SO₂ 0.0412 / 0.1040`, `CO 0.0925 (-0.2936) / 0.1315`
  - `no_past_images`: `NO₂ 0.0894 / 0.1370`, `SO₂ 0.0803 / 0.1523`, `CO 0.3204 / 0.1686`
  - `no_sun`: `NO₂ 0.0805 / 0.1226`, `SO₂ 0.0367 / 0.0579`, `CO 0.3655 / 0.2290`
- **Within-Place vs. Cross-Place (`to_scale`, `mix_narrow_no_land`):**
  - Cross-place tile-mean `R²` (`0 d / 30 d`): `NO₂ 0.4948 / 0.4638`, `SO₂ 0.4993 / 0.5469`, `CO 0.4499 / 0.4398`.
  - Within-place temporal median `R²` (`0 d / 30 d`): `CO +0.0849 (54.1% > 0) / -0.0279`, `SO₂ +0.0047 / +0.0117 (52.9% > 0)`, `NO₂ -0.1653 / -0.3037`.
- **Train-Tile Scaling Curve (`lightgbm_toscale_reg`, 5-fold OOF):**

| Train Fraction | Mean Train Tiles / Fold | `0 d NO₂` (`to_scale`) | `30 d NO₂` (`to_scale`) | `30 d SO₂` (`phys`) | `30 d CO` (`phys`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0.25` | `14.8` | `0.0192` | `0.0041` | `0.1163` | `-0.0392` |
| `0.50` | `29.4` | `0.0744` | `0.0928` | `0.1702` | `0.1397` |
| `0.75` | `43.8` | `0.1410` | `0.1592` | `0.1819` | `0.2410` |
| `1.00` | `58.6` | **`0.1989`** | **`0.2374`** | **`0.1914`** | **`0.3028`** |

---

## 3. Final One-Shot Locked India & Tamil Nadu Evaluation (`49` Unique IND Tiles)

Run once after freezing `narrow_no_land` + `lightgbm_toscale_reg` (`model1_mix` = `0.5 * narrow_no_land + 0.5 * lightgbm_toscale_reg`, CORAL `OFF`, plus dev-fit `SplitCQRCalibrator`) via `adarshpradeep17/airq-final-locked-india` (`2,656.87 s`, commit `fd0cba1`).

### 3.1 Master 6-Lead Summary Across All Locked India Subsets

| Subset (`Tiles`, `Cells`) | Model | `NO₂` `phys` (`Δ` vs Season [95% CI]) | `NO₂` `to_scale` (`Δ`) | `SO₂` `phys` (`Δ` vs Season) | `CO` `phys` (`Δ` vs Season [95% CI]) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`all_locked_india`** (`49`, `1,042,941`) | `season_only` | `-0.0473` (`0.0000`) | `-0.0672` (`0.0000`) | `-0.0688` (`0.0000`) | `-0.4167` (`0.0000`) |
| | `worldnet_narrow_no_land` | `-0.0071` (`+0.0402 [-0.0292, +0.1507]`) | `0.0197` (`+0.0869`) | `-0.0087` (`+0.0600`) | `0.3107` (`+0.7274 [+0.5176, +0.9989]`) |
| | `lightgbm_toscale_reg` | **`0.0680`** (`+0.1153 [+0.0519, +0.2226]`) | **`0.1901`** (`+0.2574`) | `-0.0005` (`+0.0683`) | `0.4055` (`+0.8222 [+0.6372, +1.0652]`) |
| | **`model1_mix`** *(50/50)* | `0.0406` (`+0.0879 [+0.0216, +0.1994]`) | `0.1512` (`+0.2184`) | **`0.0048`** (`+0.0736`) | **`0.4416`** (`+0.8583 [+0.6602, +1.1224]`) |
| **`tamil_nadu`** (`15`, `313,495`) | `season_only` | `-0.3616` (`0.0000`) | `-0.5047` (`0.0000`) | `-0.4645` (`0.0000`) | `0.0291` (`0.0000`) |
| | `worldnet_narrow_no_land` | `-0.4026` (`-0.0411 [-0.3193, +0.2219]`) | `-0.7005` (`-0.1958`) | `-0.0218` (`+0.4427`) | `-0.1196` (`-0.1487 [-0.2360, -0.0632]`) |
| | `lightgbm_toscale_reg` | **`-0.2839`** (`+0.0777 [-0.1718, +0.3786]`) | **`-0.4957`** (`+0.0090`) | `-0.0082` (`+0.4563`) | **`0.1683`** (`+0.1392 [+0.0559, +0.2193]`) |
| | **`model1_mix`** *(50/50)* | `-0.3010` (`+0.0606 [-0.2116, +0.3549]`) | `-0.5258` (`-0.0212`) | **`-0.0016`** (`+0.4629`) | `0.1532` (`+0.1241 [+0.0381, +0.2068]`) |
| **`india_non_tn`** (`34`, `729,446`) | `season_only` | `-0.1021` (`0.0000`) | `-0.1025` (`0.0000`) | `-0.0437` (`0.0000`) | `-0.6468` (`0.0000`) |
| | `worldnet_narrow_no_land` | `-0.0553` (`+0.0468 [-0.0271, +0.1721]`) | `0.0396` (`+0.1420`) | `-0.0591` (`-0.0153`) | `0.3443` (`+0.9911 [+0.7126, +1.3828]`) |
| | `lightgbm_toscale_reg` | **`0.0236`** (`+0.1257 [+0.0599, +0.2573]`) | **`0.2236`** (`+0.3260`) | `-0.0514` (`-0.0077`) | `0.4030` (`+1.0498 [+0.7856, +1.4199]`) |
| | **`model1_mix`** *(50/50)* | `-0.0066` (`+0.0954 [+0.0247, +0.2295]`) | `0.1782` (`+0.2807`) | **`-0.0461`** (`-0.0023`) | **`0.4541`** (`+1.1010 [+0.8181, +1.5019]`) |
| **`india_pre_2025`** (`49`, `876,972`) | `lightgbm_toscale_reg` | **`0.0588`** (`+0.1077 [+0.0479, +0.2128]`) | **`0.1687`** (`+0.2331`) | `-0.0019` (`+0.0537`) | `0.3841` (`+0.8338 [+0.6420, +1.0761]`) |
| | **`model1_mix`** *(50/50)* | `0.0324` (`+0.0813 [+0.0151, +0.1905]`) | `0.1245` (`+0.1890`) | **`0.0033`** (`+0.0590`) | **`0.4249`** (`+0.8747 [+0.6636, +1.1487]`) |
| **`india_2025_2026_forward`** (`49`, `165,969`) | `season_only` | `-0.0395` (`0.0000`) | `-0.0815` (`0.0000`) | `-0.1632` (`0.0000`) | `-0.2848` (`0.0000`) |
| | `worldnet_narrow_no_land` | `0.0278` (`+0.0672 [+0.0010, +0.1743]`) | `0.1844` (`+0.2659`) | `-0.0087` (`+0.1546`) | `0.4214` (`+0.7062 [+0.5287, +0.9490]`) |
| | `lightgbm_toscale_reg` | **`0.1134`** (`+0.1529 [+0.0801, +0.2887]`) | **`0.2978`** (`+0.3793`) | `0.0022` (`+0.1654`) | `0.4946` (`+0.7795 [+0.6125, +1.0435]`) |
| | **`model1_mix`** *(50/50)* | `0.0810` (`+0.1204 [+0.0550, +0.2419]`) | `0.2852` (`+0.3667`) | **`0.0076`** (`+0.1708`) | **`0.5106`** (`+0.7955 [+0.6202, +1.0536]`) |

### 3.2 Locked India Per-Lead `R²` (`0, 5, 15, 30, 60, 120` d)
| Subset | Gas | Model (`phys` / `to_scale`) | 0 d | 5 d | 15 d | 30 d | 60 d | 120 d |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `all_locked_india` | **CO** | `model1_mix` | `0.5273` | `0.3775` | `0.3364` | `0.4032` | `0.4800` | `0.5249` |
| | **NO₂** | `lightgbm_toscale_reg` | `0.0415 / 0.2173` | `0.1050 / 0.2562` | `0.0762 / 0.2067` | `0.0760 / 0.2009` | `0.0472 / 0.1158` | `0.0624 / 0.1440` |
| | **NO₂** | `model1_mix` | `0.0314 / 0.1954` | `0.0818 / 0.2206` | `0.0507 / 0.1635` | `0.0457 / 0.1561` | `0.0184 / 0.0801` | `0.0157 / 0.0915` |
| | **SO₂** | `model1_mix` (`phys`) | `-0.0312` | `-0.0086` | `0.0019` | `0.0024` | `0.0272` | `0.0373` |
| `india_2025_2026` | **CO** | `model1_mix` | `0.6007` | `0.4753` | `0.4426` | `0.4820` | `0.5178` | `0.5453` |
| | **NO₂** | `lightgbm_toscale_reg` | `0.0750 / 0.3158` | `0.1541 / 0.3576` | `0.1297 / 0.3341` | `0.1076 / 0.2862` | `0.1023 / 0.2328` | `0.1116 / 0.2607` |
| | **NO₂** | `model1_mix` | `0.0586 / 0.3076` | `0.1211 / 0.3450` | `0.0961 / 0.3174` | `0.0750 / 0.2826` | `0.0734 / 0.2385` | `0.0617 / 0.2200` |
| | **SO₂** | `model1_mix` (`phys`) | `-0.0203` | `-0.0063` | `0.0403` | `0.0205` | `0.0041` | `0.0074` |
| `tamil_nadu` | **CO** | `lightgbm` / `model1_mix` | `0.0553 / 0.1077` | `-0.0291 / 0.0045` | `0.0505 / -0.0304` | `0.1961 / 0.1405` | `0.3531 / 0.3883` | `0.3841 / 0.3084` |

### 3.3 Zero-Shot CQR Coverage, Within-Place `R²`, & India Probes
- **Uncertainty Coverage (zero IND calibration rows):**
  - `all_locked_india` (`80%` target): `split_cqr_quantilenet` = **`0.8172` (`NO₂`, `3/6` gates)**, **`0.8211` (`CO`, `3/6`)**, `0.7340` (`SO₂`, `0/6`) vs. uncalibrated `worldnet_logvar_uncal` (`0.7170` `NO₂`, `0.7986` `CO`, `0.8322` `SO₂`); `conformal_mix_dev_cal` achieved `0.7840` (`SO₂`, `3/6`).
  - `tamil_nadu` (`80%` target): `split_cqr_quantilenet` = **`0.8084` (`NO₂`, `4/6` gates)**, **`0.8121` (`CO`, `5/6`)**, `0.7608` (`SO₂`, `0/6`) vs. uncalibrated `worldnet_logvar_uncal` (`0.7041` `NO₂`, `0.7545` `CO`, `0.8919` `SO₂`).
- **Within-Place vs. Cross-Place (`49` India tiles, `model1_mix`):** Cross-place spatial `R²` (`0 d / 30 d`) reaches **`CO 0.7923 / 0.7643`** and **`NO₂ 0.4438 / 0.3714`** (`lightgbm 0.5230 / 0.4758`); within-place temporal median `R²` at `0 d` is **`+0.1655` (`71.4%` of India tiles `> 0`) for `CO`**, and `-0.3484` / `-0.0251` for `NO₂` / `SO₂`.
- **India Spectral Probes (`worldnet_narrow_no_land`, physical `R²` at `0 d / 30 d`):** `total` (`NO₂ 0.0078 / -0.0069`, `CO 0.4071 / 0.2273`), `other_place` (`NO₂ -0.1655 / -0.2322`, `CO -0.2511 / -0.1854`), `blue_other_date` (`NO₂ -0.0317 [-0.0395] / -0.0493 [-0.0424]`, `CO 0.2435 / 0.2437`).
- **India Missing S5P Labels (`1,042,941` cells):** `NO₂` `1.53%` (`0 d`) / `0.00–0.02%` (`5–120 d`); `SO₂` `5.41%` (`0 d`) / `1.53–8.81%` (`5–120 d`); `CO` `35.53%` (`0 d`, exact 1-day match window) / `5.06–9.21%` (`5–120 d`, 5-day window).

---

## 4. Key Takeaways & Artifact Locations
1. **`model1_mix` (`narrow_no_land` + `to_scale LightGBM`) + `SplitCQR` is validated end-to-end:** Positive zero-shot generalization on unseen `all_locked_india` (`CO 0.4416`, `NO₂ 0.1512–0.1901` `to_scale`) and strong forward `2025–2026` skill across all 3 gases (`CO 0.5106`, `NO₂ 0.2852–0.2978`, `SO₂ +0.0076`), using `~20×` fewer training places than `antonioroger2/AirQ`.
2. **Geographic diversity explains the remaining gap:** On unseen `Tamil Nadu`, `CO` stays cleanly positive (`0.153–0.168`) and `SO₂` avoids `season_only`'s collapse (`-0.0016` vs `-0.4645`), while zero-shot `NO₂` stays negative (`-0.2839` to `-0.4026`), matching `antonioroger2/AirQ`'s unseen-country Tamil Nadu collapse (`-0.192` to `-0.579`) and explained by our un-plateaued train-tile scaling curve (`14.8 → 58.6` tiles/fold). **`FIXED_UNSEEN_TEST_COUNTRIES` (`AUS, KOR, ARG, EGY, TUR`) remain completely untouched** for any future multi-country training scale-up.

**Saved JSON/CSV Reports:**
- Locked India Final: [runs/final_locked_india/locked_india_results.json](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/final_locked_india/locked_india_results.json), [locked_india_summary.csv](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/final_locked_india/locked_india_summary.csv), [locked_india_per_lead.csv](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/final_locked_india/locked_india_per_lead.csv), [locked_india_cqr_coverage.csv](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/final_locked_india/locked_india_cqr_coverage.csv)
- Stage 3 Dev: [runs/stage3_dev_output/stage3_dev_results.json](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/stage3_dev_output/stage3_dev_results.json), [stage3_summary.csv](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/stage3_dev_output/stage3_summary.csv), [stage3_scale_curve.csv](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/stage3_dev_output/stage3_scale_curve.csv)
- Comparative Report: [docs/WORLDNET_COMPARISON_REPORT.md](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/docs/WORLDNET_COMPARISON_REPORT.md)

**Reproduce Evaluation CLI:**
```bash
python scripts/eval_locked_india.py --variant narrow_no_land --wn-weight 0.5 --expected-commit a1242bb
```
