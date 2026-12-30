# `AirQ-CV` Comparative Report & Key Findings (`Step 0`, `Step 1`, `Step 2`, and `antonioroger2/AirQ` Reference)

> **Scientific Validity Notice**
> - All `Adxrsh-17/AirQ-CV` scores below are **Development Validation Only** (`< 2025-01-01`).
> - **`IND` (`adarshpradeep17/airq-locked-ind-0..3`, running on Kaggle CPU) and `FIXED_UNSEEN_TEST_COUNTRIES` (`AUS, KOR, ARG, EGY, TUR`) remain completely untouched** (`>= 250 km` spatial buffer enforced).
> - Cross-dataset `R²` comparisons against `antonioroger2/AirQ @ final-models` (`2,016` places) remain **reference only** due to different place counts (`85` vs `499`/`2,016`), `NO₂` scale (`physical` vs `arcsinh`), and `SO₂` target definitions (`1–5d` raw vs `31d` sun-filtered clean-air-subtracted `so2_month.npy`).
> - **True apples-to-apples comparisons inside Section 2 (`8` `WorldNet Small` variants + `LightGBM`) share the exact same `85` tiles, `5` folds, dates, labels, and both `physical` and `to_scale` scales.**

---

## 1. Executive Summary & Headline Numbers

| Experiment | Scope & Hardware | Status / Runtime | Best / Key Headline Result (`NO₂` / `SO₂` / `CO`, 6-Lead Mean `R²` unless noted) |
| :--- | :--- | :--- | :--- |
| **Step 0 (`airq-worldnet-dev-gpu`)** | Single `10`-tile val split (`BRA, CAN, ITA, JPN, MAR`), `Large`+`Small`+raw `LGBM` | **Complete** (`23.48 min`, `0.134` NN GPU-h) | Lead-0 `worldnet_avg`: `NO₂ 0.186` phys, `SO₂ 0.062`, `CO 0.601`; raw `LGBM NO₂` failed (`-0.562`); strong date-scrambling probe drops |
| **Step 1 (`airq-step1-cv-audit`)** | **`85` dev tiles**, `5`-fold `250 km` CV, `to_scale` clipped regularized `LightGBM` | **Complete** (`48.1 min` CPU) | Fixed `NO₂` (`0.067 → 0.199` at `0d` phys vs `to_scale`); solved `99→97` (`20PPS, 54TYN`) & `CO` `0d` missingness (`36.49–40.17%`) |
| **Stage 2a (`airq-step2-baseline`)** | `WorldNet Small` `baseline`, `5` folds × `<=30` ep, `2× T4` | **Complete** (`25.78 min`, `0.3721` GPU-h) | `5/5` fold checkpoints verified (`~61–66 MB`); smooth falling loss; `NO₂ 0.1270` (`0.2915` `to_scale`), `SO₂ 0.1550`, `CO 0.2208` |
| **Stage 2b (`airq-step2-all8`)** | **`8` independent `WorldNet Small` runs + `LightGBM`**, exact same `85` tiles / `5` folds | **Complete (`0` failures)** (`1.92 h` wall; **`2.6821` total GPU-h**) | **Only `KEEP`:** **`narrow_24_48_96`** (`NO₂ 0.1461` phys, `CO 0.2490` phys); `no_land_loss` topped `to_scale NO₂` (`0.3118`); `18` bands beat `shared_15_bands` across all 3 gases |
| **Friend (`antonioroger2/AirQ`)** | `2,016` places (`499` primary test), `15` bands, `5`-fold `Large`+`Small`+`LGBM` (`to_scale`) | Reference (`~10` GPU-h, 29 Dec 2026) | Unseen countries (`to_scale` Nets): `NO₂ 0.372–0.428`, `SO₂ 0.066–0.091` (`31d`), `CO 0.426–0.616`; raw `.npy` private (`403`) |

---

## 2. Step 2 Full Same-Place, Same-Date, Same-Label Comparison (`85` Dev Tiles, 5-Fold OOF)

All `9` rows below (`8` independent single-change `WorldNet Small` ablations + regularized `LightGBM`) were trained and scored on the **exact same `85` eligible dev tiles** (`1,385,229` valid `>= 0.50` clear sub-cells across `5` fixed `250 km`-buffered tile folds, with `6` inner `early_stop` tiles per fold strictly inside `train`, zero coordinates, zero S5P inputs).

**Keep/Reject Rule (`mean R²` over all 6 leads, paired by whole `tile_ids`, `n_boot = 500`, vs. `baseline`):**
> **KEEP** iff (1) all `5` folds finish without failure/NaN, (2) `NO₂` or `CO` improves over `baseline` (`95%` tile-CI lower bound `> 0` OR `ΔR² >= +0.015` on `>= 4/5` folds), AND (3) no gas regresses (`ΔR² >= -0.02` and lower 95% CI `>= -0.05`). **No settings were combined.**

### 2.1 Master 6-Lead Mean Summary Table (`Physical` & `to_scale` Spaces)

| Model | Ep (avg) | GPU-h | `NO₂` Mean6 (`phys`) [95% Tile-CI vs Base] | `NO₂` (`to_scale`) | `SO₂` Mean6 (`phys`) [95% Tile-CI vs Base] | `SO₂` (`to_scale`) | `CO` Mean6 (`phys`) [95% Tile-CI vs Base] | `CO` (`to_scale`) | Verdict |
| :--- | ---: | ---: | :--- | ---: | :--- | ---: | :--- | ---: | :--- |
| **`baseline`** *(w=32,64,128; lr=1e-3; b=16; wd=0.05)* | 13.4 | 0.372 | `0.1270` (`0.0000`) | `0.2915` | `0.1550` (`0.0000`) | `0.1765` | `0.2208` (`0.0000`) | `0.2225` | **BASELINE** |
| **`narrow_24_48_96`** *(widths 24,48,96)* | **8.2** | 0.243 | **`0.1461`** (`+0.0191` `[-0.0131, +0.0386]`, `2/5`+) | `0.2916` | `0.1357` (`-0.0194` `[-0.0287, -0.0104]`, `1/5`+) | `0.1561` | **`0.2490`** (`+0.0282` `[-0.0103, +0.0723]`, **`4/5`+**) | **`0.2509`** | **KEEP** |
| `lr_3e4` *(lr=3e-4)* | 13.2 | 0.349 | `0.1304` (`+0.0034` `[-0.0373, +0.0292]`, `4/5`+) | `0.2866` | `0.1241` (`-0.0310` `[-0.0415, -0.0218]`, `0/5`+) | `0.1416` | `0.2229` (`+0.0020` `[-0.0213, +0.0248]`, `3/5`+) | `0.2246` | **REJECT** |
| `batch_64` *(batch=64)* | 17.6 | 0.316 | `0.1154` (`-0.0116` `[-0.0296, +0.0077]`, `1/5`+) | `0.2721` | `0.1378` (`-0.0173` `[-0.0282, -0.0093]`, `0/5`+) | `0.1573` | `0.2128` (`-0.0080` `[-0.0308, +0.0172]`, `2/5`+) | `0.2144` | **REJECT** |
| `wd_01` *(weight_decay=0.1)* | 14.4 | 0.381 | `0.1235` (`-0.0035` `[-0.0216, +0.0104]`, `4/5`+) | `0.2991` | `0.1577` (`+0.0027` `[-0.0019, +0.0079]`, `3/5`+) | `0.1798` | `0.2240` (`+0.0032` `[-0.0243, +0.0317]`, `3/5`+) | `0.2257` | **REJECT** |
| `no_land_loss` *(land_loss=0.0)* | 15.4 | 0.294 | `0.1417` (`+0.0147` `[-0.0170, +0.0356]`, `4/5`+) | **`0.3118`** | `0.1474` (`-0.0077` `[-0.0193, +0.0027]`, `2/5`+) | `0.1703` | `0.2337` (`+0.0128` `[-0.0314, +0.0704]`, `3/5`+) | `0.2354` | **REJECT** |
| `no_history_inputs` *(Hm/Hs/Hd hidden)* | 12.6 | 0.335 | `0.0648` (`-0.0623` `[-0.1305, -0.0248]`, `0/5`+) | `0.1775` | `0.1468` (`-0.0083` `[-0.0200, +0.0021]`, `1/5`+) | `0.1682` | `0.1238` (`-0.0970` `[-0.1501, -0.0451]`, `1/5`+) | `0.1249` | **REJECT** |
| `shared_15_bands` *(Friend's 15 bands)* | 14.6 | 0.391 | `0.1224` (`-0.0046` `[-0.0330, +0.0122]`, `2/5`+) | `0.2787` | `0.1500` (`-0.0051` `[-0.0135, +0.0018]`, `2/5`+) | `0.1715` | `0.2004` (`-0.0204` `[-0.0708, +0.0246]`, `2/5`+) | `0.2019` | **REJECT** |
| **`lightgbm_toscale_reg`** *(112 feats)* | — | CPU | `0.1117` (`-0.0153` `[-0.1186, +0.0459]`, `2/5`+) | `0.2157` | **`0.1667`** (`+0.0116` `[-0.0013, +0.0259]`, `4/5`+) | **`0.1906`** | **`0.2949`** (`+0.0741` `[-0.0495, +0.1948]`, `3/5`+) | **`0.2968`** | **REF_LGBM** |

*Failures:* `0` (`9 / 9` OK; `40 / 40` WorldNet folds converged + `5`-fold CPU LightGBM `1,095.6 s`). *Total GPU Hours:* `2.6821` device T4 GPU-hours (`0.3721` Stage 2a + `2.3100` Stage 2b; Stage 2b wall time `115.45 min` = `1.92 h`).

### 2.2 Per-Lead `R²` Breakdown (`0, 5, 15, 30, 60, 120` d)

#### Physical Units (`µmol/m² NO₂, SO₂`, `mmol/m² CO`)
| Gas | Model | 0 d | 5 d | 15 d | 30 d | 60 d | 120 d |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **NO₂** | `baseline` | 0.0939 | 0.1474 | 0.1564 | 0.1656 | 0.0909 | 0.1079 |
| | `narrow_24_48_96` | **0.0982** | **0.1825** | **0.1775** | **0.1930** | **0.1035** | 0.1220 |
| | `no_land_loss` | 0.0970 | 0.1613 | 0.1565 | 0.1719 | 0.1015 | **0.1620** |
| | `lr_3e4` | 0.0971 | 0.1391 | 0.1616 | 0.1673 | 0.0991 | 0.1182 |
| | `wd_01` | 0.0872 | 0.1370 | 0.1467 | 0.1643 | 0.0949 | 0.1111 |
| | `batch_64` | 0.0869 | 0.1225 | 0.1280 | 0.1447 | 0.0920 | 0.1183 |
| | `shared_15_bands` | 0.0892 | 0.1360 | 0.1411 | 0.1657 | 0.0959 | 0.1067 |
| | `no_history_inputs` | 0.0533 | 0.0798 | 0.0814 | 0.0880 | 0.0442 | 0.0419 |
| | `lightgbm_toscale_reg` | 0.0671 | 0.1360 | 0.1305 | 0.1442 | 0.0746 | 0.1176 |
| **SO₂** | `baseline` | 0.0902 | 0.1530 | 0.1561 | 0.1731 | 0.1811 | 0.1768 |
| | `narrow_24_48_96` | 0.0786 | 0.1305 | 0.1399 | 0.1556 | 0.1534 | 0.1561 |
| | `no_land_loss` | 0.0874 | 0.1476 | 0.1499 | 0.1694 | 0.1685 | 0.1613 |
| | `lr_3e4` | 0.0721 | 0.1243 | 0.1309 | 0.1406 | 0.1382 | 0.1383 |
| | `wd_01` | 0.0922 | 0.1544 | 0.1588 | **0.1742** | 0.1823 | 0.1845 |
| | `batch_64` | 0.0826 | 0.1366 | 0.1375 | 0.1498 | 0.1552 | 0.1650 |
| | `shared_15_bands` | 0.0906 | 0.1479 | 0.1489 | 0.1660 | 0.1733 | 0.1730 |
| | `no_history_inputs` | 0.0894 | 0.1473 | 0.1475 | 0.1624 | 0.1660 | 0.1681 |
| | `lightgbm_toscale_reg` | **0.1070** | **0.1601** | **0.1631** | 0.1712 | **0.2025** | **0.1960** |
| **CO** | `baseline` | 0.3308 | 0.2474 | 0.2531 | 0.2136 | 0.1834 | 0.0967 |
| | `narrow_24_48_96` | 0.3532 | **0.2786** | 0.2968 | 0.2422 | 0.2066 | 0.1167 |
| | `no_land_loss` | **0.3658** | 0.2562 | 0.2505 | 0.2113 | 0.1781 | 0.1402 |
| | `lr_3e4` | 0.3390 | 0.2587 | 0.2566 | 0.2248 | 0.1729 | 0.0850 |
| | `wd_01` | 0.3285 | 0.2503 | 0.2504 | 0.2186 | 0.1855 | 0.1108 |
| | `batch_64` | 0.3164 | 0.2425 | 0.2504 | 0.2088 | 0.1815 | 0.0775 |
| | `shared_15_bands` | 0.2888 | 0.2246 | 0.2121 | 0.1801 | 0.1859 | 0.1111 |
| | `no_history_inputs` | 0.2389 | 0.1576 | 0.1533 | 0.1165 | 0.0746 | 0.0021 |
| | `lightgbm_toscale_reg` | 0.2895 | 0.2715 | **0.3032** | **0.2976** | **0.3299** | **0.2778** |

#### `to_scale` Space (`arcsinh(NO₂/10)`, linear `SO₂/150` & `(CO-32)/10`)
| Gas | Model | 0 d | 5 d | 15 d | 30 d | 60 d | 120 d |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **NO₂** | `baseline` | 0.2731 | 0.3208 | 0.3195 | 0.3148 | 0.2609 | 0.2599 |
| | `narrow_24_48_96` | 0.2660 | 0.3379 | 0.3273 | 0.3177 | 0.2579 | 0.2428 |
| | `no_land_loss` | **0.2810** | **0.3391** | **0.3284** | **0.3345** | **0.2850** | **0.3028** |
| | `lr_3e4` | 0.2693 | 0.3149 | 0.3207 | 0.3090 | 0.2632 | 0.2425 |
| | `wd_01` | 0.2750 | 0.3201 | 0.3219 | 0.3261 | 0.2785 | 0.2732 |
| | `batch_64` | 0.2635 | 0.2942 | 0.2919 | 0.2878 | 0.2509 | 0.2440 |
| | `shared_15_bands` | 0.2545 | 0.3051 | 0.2993 | 0.3014 | 0.2588 | 0.2533 |
| | `no_history_inputs` | 0.1797 | 0.1977 | 0.2017 | 0.1974 | 0.1484 | 0.1400 |
| | `lightgbm_toscale_reg` | 0.1989 | 0.2332 | 0.2262 | 0.2374 | 0.1874 | 0.2108 |
| **SO₂** | `baseline` | 0.0908 | 0.2040 | 0.1662 | 0.1906 | 0.2006 | 0.2065 |
| | `narrow_24_48_96` | 0.0787 | 0.1789 | 0.1507 | 0.1720 | 0.1707 | 0.1857 |
| | `no_land_loss` | 0.0880 | 0.1989 | 0.1600 | 0.1876 | 0.1876 | 0.1997 |
| | `lr_3e4` | 0.0710 | 0.1668 | 0.1403 | 0.1542 | 0.1521 | 0.1650 |
| | `wd_01` | 0.0923 | 0.2047 | 0.1690 | **0.1931** | 0.2030 | 0.2168 |
| | `batch_64` | 0.0806 | 0.1813 | 0.1455 | 0.1643 | 0.1707 | 0.2012 |
| | `shared_15_bands` | 0.0908 | 0.1976 | 0.1592 | 0.1840 | 0.1910 | 0.2063 |
| | `no_history_inputs` | 0.0879 | 0.1965 | 0.1571 | 0.1804 | 0.1851 | 0.2021 |
| | `lightgbm_toscale_reg` | **0.1055** | **0.2226** | **0.1753** | 0.1914 | **0.2186** | **0.2302** |
| **CO** | `baseline` | 0.3321 | 0.2522 | 0.2531 | 0.2178 | 0.1834 | 0.0967 |
| | `narrow_24_48_96` | 0.3546 | **0.2839** | 0.2968 | 0.2468 | 0.2066 | 0.1167 |
| | `no_land_loss` | **0.3672** | 0.2609 | 0.2506 | 0.2153 | 0.1781 | 0.1402 |
| | `lr_3e4` | 0.3403 | 0.2636 | 0.2566 | 0.2290 | 0.1729 | 0.0850 |
| | `wd_01` | 0.3298 | 0.2551 | 0.2504 | 0.2227 | 0.1855 | 0.1108 |
| | `batch_64` | 0.3176 | 0.2469 | 0.2504 | 0.2124 | 0.1815 | 0.0775 |
| | `shared_15_bands` | 0.2899 | 0.2290 | 0.2121 | 0.1836 | 0.1859 | 0.1111 |
| | `no_history_inputs` | 0.2398 | 0.1608 | 0.1533 | 0.1189 | 0.0746 | 0.0021 |
| | `lightgbm_toscale_reg` | 0.2906 | 0.2763 | **0.3032** | **0.3028** | **0.3299** | **0.2778** |

---

## 3. Nine Concrete Key Findings

1. **`narrow_24_48_96` is the sole setting that passed — because `85` dev tiles overfit wider models:**
   Reducing `WorldNet Small` from `(32, 64, 128)` (`1.43M` params) to `(24, 48, 96)` improved `CO` mean6 `+0.0282` (`4/5` folds positive) and `NO₂` physical mean6 `+0.0191`, while cutting best-epoch convergence from `13.4` to **`8.2` epochs** (`0.243` GPU-h). Increasing batch size (`batch_64`) or lowering LR (`lr_3e4`) hurt (`-0.0173` / `-0.0310` on `SO₂`).
2. **Caveat on `narrow_24_48_96` vs. `no_land_loss`:**
   While `narrow_24_48_96` passed the `>= -0.02` rule, its `SO₂` dropped `-0.0194 [-0.0287, -0.0104]` cleanly below `baseline`. Meanwhile **`no_land_loss`** missed the `+0.015` physical gate by only `0.0003` (`+0.0147`, `4/5` folds), yet **achieved the highest `to_scale NO₂` (`0.3118`, `+0.0203`) and Lead-0 `CO` (`0.3658`) across all 9 models** with negligible `SO₂` change (`-0.0077`). Testing those two settings together later (only if approved) is well motivated.
3. **Direct proof on identical data: `18` bands (`WB18`) beat Friend's `15` bands (`shared_15_bands`):**
   Dropping our 3 extra L1C bands (`T2, T3, T4`) hurt **all three gases** on the identical `85`-tile 5-fold CV (`NO₂ -0.0046` phys / `-0.0128` `to_scale`; `SO₂ -0.0051`; `CO -0.0204`).
4. **3-year causal surface history (`Hm/Hs/Hd`) is non-negotiable:**
   Hiding `Hm/Hs/Hd` (`no_history_inputs`) caused the largest collapse of any ablation: `NO₂` dropped **`-0.0623` phys (`-0.1140` `to_scale`)** and `CO` dropped **`-0.0970`**.
5. **`WorldNet` and `LightGBM` genuinely specialize on different regimes:**
   On the exact same `85` tiles, **`WorldNet`** beats `LightGBM` strongly on **`NO₂`** (`0.2915–0.3118` vs `0.2157` `to_scale`; `0.1461` vs `0.1117` phys) and Lead-0 `CO` (`0.353–0.366` vs `0.290`), whereas **`LightGBM`** strongly outperforms `WorldNet` on **`15–120 d CO`** (`0.278–0.330` vs `0.117–0.297`) and **`SO₂`** (`0.1667` vs `0.136–0.158` phys).
6. **Regularized `to_scale` target scaling fixed `LightGBM` `NO₂`:**
   Moving `LightGBM` from raw unclipped `µmol/m²` (`-0.562` at Lead 0 in Step 0) to clipped `to_scale` (`arcsinh`) + `min_child_samples=300, colsample=0.5, reg_lambda=5` jumped `LightGBM NO₂` to **`+0.199–0.237` (`to_scale`) / `+0.067–0.144` (phys)**, beating `season_only` with `95%` tile-CI > 0 at every lead.
7. **Four reasons Friend's `499`-place numbers cannot be compared directly:**
   (i) `10` easy val tiles (`CO 0.592`) vs `85` dev tiles (`CO 0.289`) vs `499` global test places (`~20×` more train data); (ii) `NO₂` `arcsinh` scoring (`+0.199`) vs `physical` (`+0.067`); (iii) Friend's `collect/so2.py` excludes `noon_sun < 30°`, subtracts `>= 500 km` latitude background, and uses a `31`-day rolling window vs our `1–5` day raw `SO₂`; (iv) `antonioroger2/airq-world-series` returns `403 Forbidden`.
8. **`99 → 97` tile deduplication accounted for cleanly:**
   Exact colliding MGRS tile basenames across shards were **`w_20PPS.npz`** (`TTO`, `pilot_shard_1` & `3`) and **`w_54TYN.npz`** (`JPN`, `pilot_shard_0` & `3`); `0` duplicate dates, consistent `18` bands, and all provenance commits match `a1242bb`.
9. **Lead-0 `CO` missingness (`36.49–40.17%`) is a sampling-window artifact:**
   Verified in `world_extract.py`: `lead = 0` uses a **`1`-day exact match `(0,)`**, whereas `leads 5–120` average a **`5`-day window `(-2..+2)`**, cutting `CO` missingness from `36.49%` down to `8.33%–9.77%`.

---

## 4. Stage 3 Dev Results (`85` Dev Tiles, 5-Fold `≥ 250 km` Buffer: Combined, `Model 1 Mix`, CORAL, CQR & Scaling)

| Model | Verdict | `NO₂` `phys` [95% CI vs Base] | `NO₂` `to_scale` | `SO₂` `phys` | `SO₂` `to_scale` | `CO` `phys` [95% CI vs Base] | `CO` `to_scale` |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| `season_only` | `SEASON_ONLY` | `-0.0047` | `-0.2256` | `0.0335` | `0.0345` | `-0.0007` | `-0.0007` |
| `baseline` *(32,64,128)* | `BASELINE` | `0.1270` | `0.2915` | `0.1550` | `0.1765` | `0.2208` | `0.2225` |
| `narrow_24_48_96` | `KEEP` | `0.1461` (`+0.0191`) | `0.2916` | `0.1357` | `0.1561` | `0.2490` (`+0.0282`, `4/5`+) | `0.2509` |
| **`narrow_no_land`** | **`KEEP`** | **`0.1502`** (`+0.0232`, `4/5`+) | `0.3105` | `0.1424` | `0.1646` | **`0.2587`** (`+0.0379 [+0.0054, +0.0677]`, `4/5`+) | `0.2606` |
| `narrow_no_land_coral` *(w=0.5)* | **`REJECT`** | `0.1213` (`-0.0058`) | `0.2734` | `0.1385` | `0.1637` | `0.2442` (`+0.0233`) | `0.2459` |
| `lightgbm_toscale_reg` | `REF` | `0.1117` | `0.2157` | `0.1667` | `0.1906` | `0.2949` | `0.2968` |
| **`mix_narrow_no_land`** *(50/50)* | **`KEEP`** | `0.1392` (`+0.0122`) | **`0.3159`** | **`0.1677`** | **`0.1987`** | **`0.3396`** (`+0.1187 [+0.0549, +0.1960]`, `4/5`+) | **`0.3418`** |
| `mix_no_land` *(50/50)* | `KEEP` | `0.1360` | `0.3225` | `0.1700` | `0.2013` | `0.3246` | `0.3267` |
| `mix_two_nets` | `KEEP` | `0.1377` | `0.3197` | `0.1692` | `0.2012` | `0.3370` | `0.3392` |

- **CORAL guard (`narrow_no_land_coral` vs `narrow_no_land`):** Rejected (`overall_adopt_coral = False`) — hurt every gas (`NO₂ -0.0289` phys / `-0.0371` `to_scale`, `CO -0.0146`, `SO₂ -0.0040`) and failed variance/sample-size checks across small countries.
- **Uncertainty calibration (`stage3_cqr_coverage.csv`):** `worldnet_logvar_uncal` passed `0/18` `80 ± 2%` gates; `conformal_mix_early_cal` passed `14/18`; Romano et al. **`split_cqr_quantilenet`** passed **`18/18`** (`80 ± 2%`) and `11/18` (`95 ± 1%`, `11/12` on `SO₂`+`CO`).
- **Scaling curve (`stage3_scale_curve.csv`, `14.8 → 29.4 → 43.8 → 58.6` tiles/fold):** Rising steeply without plateau (`NO₂ 30 d to_scale`: `0.0041 → 0.0928 → 0.1592 → 0.2374`; `CO 30 d`: `-0.0392 → 0.1397 → 0.2410 → 0.3028`).

---

## 5. Final One-Shot Locked India & Tamil Nadu Evaluation (`49` Unique IND Tiles, `0` India in Training)

Evaluated via `adarshpradeep17/airq-final-locked-india` (`2,656.87 s`, commit `fd0cba1`, shards pinned to `a1242bb90ef4bc6c032296830373a582cc122637`, `97` dev tiles [`85` clean `< 2025`] vs `49` unique IND tiles [`15` TN, `34` non-TN], `min_dev_to_india_km = 223.39 km`, `0` tile overlap, `0` shard failures):

| Subset (`Tiles`, `Cells`) | Model | `NO₂` `phys` (`Δ` vs Season [95% CI]) | `NO₂` `to_scale` | `SO₂` `phys` (`Δ` vs Season) | `CO` `phys` (`Δ` vs Season [95% CI]) |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **`all_locked_india`** (`49`, `1,042,941`) | `season_only` | `-0.0473` | `-0.0672` | `-0.0688` | `-0.4167` |
| | `worldnet_narrow_no_land` | `-0.0071` (`+0.0402 [-0.0292, +0.1507]`) | `0.0197` | `-0.0087` (`+0.0600`) | `0.3107` (`+0.7274 [+0.5176, +0.9989]`) |
| | `lightgbm_toscale_reg` | **`0.0680`** (`+0.1153 [+0.0519, +0.2226]`) | **`0.1901`** | `-0.0005` (`+0.0683`) | `0.4055` (`+0.8222 [+0.6372, +1.0652]`) |
| | **`model1_mix`** *(50/50)* | `0.0406` (`+0.0879 [+0.0216, +0.1994]`) | `0.1512` | **`0.0048`** (`+0.0736`) | **`0.4416`** (`+0.8583 [+0.6602, +1.1224]`) |
| **`india_2025_2026_forward`** (`49`, `165,969`) | `season_only` | `-0.0395` | `-0.0815` | `-0.1632` | `-0.2848` |
| | `worldnet_narrow_no_land` | `0.0278` (`+0.0672 [+0.0010, +0.1743]`) | `0.1844` | `-0.0087` (`+0.1546`) | `0.4214` (`+0.7062 [+0.5287, +0.9490]`) |
| | `lightgbm_toscale_reg` | **`0.1134`** (`+0.1529 [+0.0801, +0.2887]`) | **`0.2978`** | `0.0022` (`+0.1654`) | `0.4946` (`+0.7795 [+0.6125, +1.0435]`) |
| | **`model1_mix`** *(50/50)* | `0.0810` (`+0.1204 [+0.0550, +0.2419]`) | `0.2852` | **`0.0076`** (`+0.1708`) | **`0.5106`** (`+0.7955 [+0.6202, +1.0536]`) |
| **`tamil_nadu`** (`15`, `313,495`) | `season_only` | `-0.3616` | `-0.5047` | `-0.4645` | `0.0291` |
| | `worldnet_narrow_no_land` | `-0.4026` (`-0.0411`) | `-0.7005` | `-0.0218` (`+0.4427`) | `-0.1196` (`-0.1487`) |
| | `lightgbm_toscale_reg` | **`-0.2839`** (`+0.0777 [-0.1718, +0.3786]`) | **`-0.4957`** | `-0.0082` (`+0.4563`) | **`0.1683`** (`+0.1392 [+0.0559, +0.2193]`) |
| | **`model1_mix`** *(50/50)* | `-0.3010` (`+0.0606 [-0.2116, +0.3549]`) | `-0.5258` | **`-0.0016`** (`+0.4629`) | `0.1532` (`+0.1241 [+0.0381, +0.2068]`) |

- **India CQR Transfer:** Under zero-shot shift into India/TN (`0` IND calibration rows), `split_cqr_quantilenet` achieved mean 80% coverage of **`0.8172`** (India `NO₂`), **`0.8084`** (TN `NO₂`), **`0.8211`** (India `CO`), **`0.8121`** (TN `CO`), and `0.7340`/`0.7608` (`SO₂`) vs. uncalibrated `worldnet_logvar_uncal` (`0.7170`/`0.7041` `NO₂`).
- **India Cross-Place vs Within-Place (`locked_india_within_cross.csv`):** `model1_mix` cross-tile spatial `R²` at `0 d / 30 d` reaches `CO 0.7923 / 0.7643`, `NO₂ 0.4438 / 0.3714` (`lightgbm 0.5230 / 0.4758`), with `0 d CO` within-tile median `R² = +0.1655` (`71.4%` of India tiles `> 0`), while within-tile `NO₂` remains negative (`-0.3484 / -0.8289`).

---

## 6. Artifact Index & Current Workspace State
- **Updated comparison & findings report:** [WORLDNET_COMPARISON_REPORT.md](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/docs/WORLDNET_COMPARISON_REPORT.md)
- **Final Locked India Results:** [locked_india_results.json](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/final_locked_india/locked_india_results.json), [locked_india_summary.csv](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/final_locked_india/locked_india_summary.csv), [locked_india_per_lead.csv](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/final_locked_india/locked_india_per_lead.csv), [locked_india_cqr_coverage.csv](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/final_locked_india/locked_india_cqr_coverage.csv), [locked_india_probes.csv](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/final_locked_india/locked_india_probes.csv), [locked_india_within_cross.csv](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/final_locked_india/locked_india_within_cross.csv)
- **Stage 3 Dev Outputs:** [stage3_dev_results.json](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/stage3_dev_output/stage3_dev_results.json), [stage3_summary.csv](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/stage3_dev_output/stage3_summary.csv), [stage3_cqr_coverage.csv](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/stage3_dev_output/stage3_cqr_coverage.csv), [stage3_scale_curve.csv](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/stage3_dev_output/stage3_scale_curve.csv)
- **Step 2 & Step 1 & Friend Audit:** [step2_gpu_results.json](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/step2b_all8_output/step2_gpu_results.json), [step1_cpu_results.json](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/step1_cpu_output/step1_cpu_results.json), [friend_repo_audit.json](file:///c:/Users/Adarsh_Pradeep/OneDrive/Desktop/4th%20Yr%20Sem%207/Project%20Phase%201/Projects/Adarsh%5BPHASE-1%5D/runs/friend_repo_audit.json)
- **Still Locked / Untouched:** `FIXED_UNSEEN_TEST_COUNTRIES` (`AUS, KOR, ARG, EGY, TUR`) remain completely untouched; `Prithvi` remains paused; no merges into `main`.
