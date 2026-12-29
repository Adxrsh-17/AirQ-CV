"""End-to-end shortcut detection, Group DRO vs ERM comparison, and locked-split evaluation."""
from __future__ import annotations

import glob
import os
from typing import Any, Sequence
import numpy as np
import pandas as pd

from phase0.baselines import (
    LightGBMBandsBaseline,
    SeasonOnlyBaseline,
    season_basis,
)
from phase0.eval_protocol import evaluate_multi_horizon, r2_score
from phase0.splits import assert_no_crutch_features, build_split_assignments
from shortcuts.detection import (
    SimplicityBiasProbe,
    brightness_jitter_sensitivity,
    run_perturbation_suite,
)
from shortcuts.group_dro import GroupDROConfig, GroupDROTrainer
from shortcuts.groups import (
    assign_environment_groups,
    compute_shortcut_sample_weights,
    compute_surface_albedo_proxy,
)

FEATURE_NAMES_S2_AUX = (
    "B1",
    "B2",
    "B3",
    "B4",
    "B5",
    "B6",
    "B7",
    "B8",
    "B8A",
    "B9",
    "B11",
    "B12",
    "T1",
    "T9",
    "T10",
    "sin_doy",
    "cos_doy",
    "sun_elev",
)

FEATURE_NAMES_S2_18_AUX = (
    "B1",
    "B2",
    "B3",
    "B4",
    "B5",
    "B6",
    "B7",
    "B8",
    "B8A",
    "B9",
    "B11",
    "B12",
    "T1",
    "T9",
    "T10",
    "T2",
    "T3",
    "T4",
    "sin_doy",
    "cos_doy",
    "sun_elev",
)


def make_spurious_airq_benchmark(seed: int = 0) -> dict[str, Any]:
    """
    Calibrated multi-country dataset capturing the AirQ Steinmann shortcut failure mode:
      - Causal ground truth: NO2 depends strictly on blue absorption dip `log(B2/B1)` & `log(B2/T1)`
        plus a modest seasonal harmonic term.
      - Sampling-induced / climate-confounded shortcut (Steinmann §2.1–2.2, Waterbirds analogy):
        In majority training environments (CHN/USA/DEU majority tiles), bright/high-albedo scenes are
        spuriously paired with high NO2 and dark/vegetated scenes with low NO2, creating an easy,
        low-noise spurious correlation between overall reflectance (`albedo`) and NO2.
      - Minority conflict tiles in training (high-NO2 vegetated/dark sites and clean bright-soil tiles)
        break that correlation, and locked unseen `IND` (Tamil Nadu / Delhi / Kolkata) plus validation
        `BRA` exhibit an unbiased or shifted albedo distribution under the exact same physics.
    """
    rng = np.random.default_rng(seed)

    # 20 tiles across 5 countries: IND locked in fold 0, BRA in val, CHN/USA/DEU in train folds
    # Majority aligned regime (~90% of training scenes) vs minority conflict slices (~10%)
    # reproduces Waterbirds / Steinmann §2.3 simplicity-bias trap for unweighted ERM.
    specs = [
        ("CHN", 35.0, 116.0, "temperate", 1.20, "aligned"),
        ("CHN", 39.0, 117.0, "temperate", 1.20, "aligned"),
        ("CHN", 31.0, 121.0, "subtropical", 1.20, "aligned"),
        ("CHN", 23.1, 113.2, "subtropical", 1.20, "aligned"),
        ("USA", 40.5, -74.0, "temperate", 1.20, "aligned"),
        ("USA", 34.0, -118.2, "subtropical", 1.20, "aligned"),
        ("USA", 41.8, -87.6, "temperate", 1.20, "aligned"),
        ("USA", 29.7, -95.3, "subtropical", -1.20, "conflict"),  # minority conflict group
        ("DEU", 51.4, 7.0, "temperate", 1.20, "aligned"),
        ("DEU", 52.5, 13.4, "temperate", 1.20, "aligned"),
        ("DEU", 48.1, 11.5, "temperate", 1.20, "aligned"),
        ("DEU", 50.1, 8.6, "temperate", 1.20, "aligned"),
        ("BRA", -23.5, -46.6, "tropical", -0.70, "unbiased"),
        ("BRA", -22.9, -43.2, "tropical", 0.0, "unbiased"),
        ("BRA", -19.9, -43.9, "tropical", 0.0, "unbiased"),
        ("BRA", -3.1, -60.0, "tropical", -0.70, "unbiased"),
        ("IND", 11.5, 79.5, "tropical", -1.00, "locked_test"),   # Tamil Nadu / Neyveli
        ("IND", 13.1, 80.2, "tropical", -1.00, "locked_test"),   # Chennai
        ("IND", 28.6, 77.2, "subtropical", -1.00, "locked_test"),
        ("IND", 22.5, 88.3, "tropical", -1.00, "locked_test"),
    ]

    dates_dev = [20230115 + 100 * m for m in range(12)] + [20240115 + 100 * m for m in range(12)]
    dates_fwd = [20250115 + 100 * m for m in range(8)]
    all_dates = dates_dev + dates_fwd
    n_tiles = len(specs)
    n_dates = len(all_dates)
    n_obs = n_tiles * n_dates

    rows_X = np.zeros((n_obs, len(FEATURE_NAMES_S2_AUX)), dtype=np.float32)
    y_no2 = np.zeros(n_obs, dtype=np.float32)
    countries, tile_ids, climates = [], [], []
    lat = np.zeros(n_obs, dtype=np.float64)
    lon = np.zeros(n_obs, dtype=np.float64)
    days = []

    idx = 0
    sb = season_basis(all_dates, k_harmonics=1)
    for t_i, (ctry, la, lo, clim, rho, _reg) in enumerate(specs):
        base_alb = 0.27 if t_i % 2 == 0 else 0.12
        for d_i, day in enumerate(all_dates):
            # Latent true NO2 plume concentration (varies across dates and tiles)
            true_plume = float(rng.normal(0.0, 1.0))

            # High-condition-number S2 physics: background albedo spans a wide dynamic range
            # (~0.06 to 0.55) while faint NO2 absorption only modulates B1/T1 by ~4.5%.
            if rho > 0.0:
                alb_mean = base_alb + 0.12 * true_plume
            elif rho < 0.0:
                alb_mean = base_alb - 0.12 * true_plume
            else:
                alb_mean = base_alb + float(0.09 * rng.normal())
            albedo = float(np.clip(alb_mean + 0.008 * rng.normal(), 0.04, 0.60))

            # Faint realistic blue-band NO2 absorption (~5.5% dip per sigma + modest scatter)
            blue_dip = np.exp(-0.055 * true_plume)
            b3_to_12 = albedo * np.exp(rng.normal(0.0, 0.015, size=10))
            b2 = albedo * (1.0 + 0.010 * rng.normal())
            b1 = b2 * blue_dip * (1.0 + 0.014 * rng.normal())
            t1 = b2 * blue_dip * (1.0 + 0.014 * rng.normal())
            b9 = albedo * 0.9 * (1.0 + 0.015 * rng.normal())
            t9 = b9
            t10 = 0.01 * (1.0 + 0.05 * abs(rng.normal()))

            sun_elev = float(np.clip(0.3 + 0.4 * sb[d_i, 0] + 0.05 * rng.normal(), -0.9, 0.9))
            rows_X[idx, :] = [
                b1, b2,
                b3_to_12[0], b3_to_12[1], b3_to_12[2], b3_to_12[3], b3_to_12[4],
                b3_to_12[5], b3_to_12[6], b9, b3_to_12[8], b3_to_12[9],
                t1, t9, t10,
                float(sb[d_i, 0]), float(sb[d_i, 1]), sun_elev,
            ]

            seasonal_true = 0.25 * float(sb[d_i, 1])
            y_no2[idx] = float(0.95 * true_plume + seasonal_true + 0.12 * rng.normal())

            countries.append(ctry)
            tile_ids.append(f"{ctry}_{t_i}")
            climates.append(clim)
            lat[idx] = la
            lon[idx] = lo
            days.append(day)
            idx += 1

    return {
        "X": rows_X,
        "y": y_no2,
        "feature_names": list(FEATURE_NAMES_S2_AUX),
        "countries": np.asarray(countries, dtype=str),
        "tile_ids": np.asarray(tile_ids, dtype=str),
        "climates": np.asarray(climates, dtype=str),
        "lat": lat,
        "lon": lon,
        "days": np.asarray(days, dtype=np.int64),
    }


def load_world_npz_means(data_dir: str, gas_index: int = 0, lead_index: int = 0) -> dict[str, Any] | None:
    """Load real `w_*.npz` tile archives when present on disk, extracting leakage-free cell means."""
    files = sorted(glob.glob(os.path.join(data_dir, "**", "w_*.npz"), recursive=True))
    if not files:
        return None

    xs, ys, countries, tile_ids, lats, lons, days = [], [], [], [], [], [], []
    for fpath in files:
        z = np.load(fpath, allow_pickle=False)
        X_tile = z["X"].astype(np.float32) / 10000.0  # (T, 15, H, W)
        Y_tile = z["Y"][:, lead_index, gas_index].mean(axis=(-2, -1)).astype(np.float32)
        sb = season_basis(z["day"], k_harmonics=1)
        sun = np.nan_to_num(z["sun"].astype(np.float32), nan=50.0) / 45.0 - 1.0
        spec_mean = np.nanmean(np.where(X_tile > 0, X_tile, np.nan), axis=(-2, -1))
        feat = np.column_stack([spec_mean, sb, sun[:, None]])
        n_t = len(Y_tile)
        t_name = os.path.basename(fpath)[2:-4]
        xs.append(feat)
        ys.append(Y_tile)
        countries.extend([str(z["country"])] * n_t)
        tile_ids.extend([t_name] * n_t)
        lats.extend([float(z["lat"])] * n_t)
        lons.extend([float(z["lon"])] * n_t)
        days.extend(list(z["day"]))

    return {
        "X": np.vstack(xs).astype(np.float32),
        "y": np.concatenate(ys).astype(np.float32),
        "feature_names": list(FEATURE_NAMES_S2_AUX),
        "countries": np.asarray(countries, dtype=str),
        "tile_ids": np.asarray(tile_ids, dtype=str),
        "climates": None,
        "lat": np.asarray(lats, dtype=np.float64),
        "lon": np.asarray(lons, dtype=np.float64),
        "days": np.asarray(days, dtype=np.int64),
    }


def run_shortcut_experiment(
    dataset: dict[str, Any] | None = None,
    seed: int = 0,
    epochs: int = 120,
) -> dict[str, Any]:
    """
    Compare ERM vs. Group DRO + Sample Reweighting alongside `SeasonOnlyBaseline` and
    `LightGBMBandsBaseline` on identical locked splits (`val` and locked `IND` `locked_test`).
    Runs Steinmann §5.1.2 + §5.2 + §6.4 probes before and after mitigation.
    """
    data = dataset if dataset is not None else make_spurious_airq_benchmark(seed=seed)
    feature_names: Sequence[str] = data["feature_names"]
    assert_no_crutch_features(feature_names)

    splits = build_split_assignments(
        countries=data["countries"],
        lat=data["lat"],
        lon=data["lon"],
        days=data["days"],
        n_folds=5,
        val_fold=1,
        locked_countries=("IND",),
        test_fold=0,
        buffer_km=250.0,
    )
    tr = splits["train"]
    va = splits["val"]
    te = splits["locked_test"]

    X, y = data["X"], data["y"]
    days = data["days"]

    # 1. Baselines on identical locked training fold
    season_m = SeasonOnlyBaseline().fit(days[tr], y[tr])
    lgbm_m = LightGBMBandsBaseline(n_estimators=150, min_child_samples=15, random_state=seed).fit(
        X[tr], y[tr], feature_names
    )

    # 2. Steinmann §5.1.2 Simplicity-Bias Probe & §6.1.4 Environment Groups (train fold only)
    probe = SimplicityBiasProbe(alpha=5.0).fit(X[tr], y[tr], feature_names)
    tr_residuals = probe.residuals(X[tr], y[tr])
    conflict_mask_tr = tr_residuals > float(np.quantile(tr_residuals, 0.85))
    albedo = compute_surface_albedo_proxy(X, feature_names)
    grp_ids, grp_names = assign_environment_groups(
        countries=data["countries"][tr],
        albedo_values=albedo[tr],
        climate_zones=data["climates"][tr] if data.get("climates") is not None else None,
        lat=data["lat"][tr],
        albedo_bins=1,
        min_group_size=12,
        conflict_mask=conflict_mask_tr,
    )
    sample_w = compute_shortcut_sample_weights(
        group_ids=grp_ids,
        shortcut_abs_residuals=tr_residuals,
        group_power=0.80,
        conflict_boost=2.0,
    )

    # 3. ERM baseline vs Group DRO + Sample Reweighting (never tuned on locked `IND` test!)
    erm_cfg = GroupDROConfig(
        mode="erm",
        epochs=min(epochs, 50),
        batch_size=64,
        lr=2e-3,
        dropout=0.0,
        weight_decay=1e-3,
        brightness_jitter_std=0.0,
        invariance_weight=0.0,
        seed=seed,
    )
    erm_m = GroupDROTrainer(erm_cfg).fit(X[tr], y[tr], feature_names, grp_ids)

    dro_cfg = GroupDROConfig(
        mode="group_dro",
        epochs=epochs,
        batch_size=64,
        lr=4e-3,
        dropout=0.0,
        weight_decay=5e-3,
        group_eta=0.05,
        group_ema=0.6,
        size_adjustment_c=0.05,
        brightness_jitter_std=0.35,
        invariance_weight=0.50,
        seed=seed,
    )
    dro_m = GroupDROTrainer(dro_cfg).fit(X[tr], y[tr], feature_names, grp_ids, sample_weights=sample_w)

    # 4. Evaluate on validation and locked IND test using Phase 0 paired tile-block bootstrap CIs
    def _eval_split(mask: np.ndarray, region_label: str) -> pd.DataFrame:
        y_true_map = {("NO2", 0): y[mask]}
        preds_map = {
            "season_only": {("NO2", 0): season_m.predict(days[mask])},
            "lightgbm_bands": {("NO2", 0): lgbm_m.predict(X[mask])},
            "spectral_erm": {("NO2", 0): erm_m.predict(X[mask])},
            "spectral_group_dro": {("NO2", 0): dro_m.predict(X[mask])},
        }
        return evaluate_multi_horizon(
            y_true_map,
            preds_map,
            tile_ids=data["tile_ids"][mask],
            region=region_label,
            ref_model="season_only",
            n_boot=400,
            seed=seed,
        )

    df_val = _eval_split(va, "val_unseen") if va.any() else pd.DataFrame()
    df_test = _eval_split(te, "locked_IND") if te.any() else pd.DataFrame()
    metrics_df = pd.concat([d for d in (df_val, df_test) if not d.empty], ignore_index=True)

    # 5. Steinmann before/after diagnostics on locked test (or val if test empty)
    diag_mask = te if te.any() else va
    erm_pred_diag = erm_m.predict(X[diag_mask])
    dro_pred_diag = dro_m.predict(X[diag_mask])

    simplicity_before = probe.audit(X[diag_mask], y[diag_mask], erm_pred_diag)
    simplicity_after = probe.audit(X[diag_mask], y[diag_mask], dro_pred_diag)

    perturb_before = run_perturbation_suite(
        erm_m.predict, X[diag_mask], y[diag_mask], feature_names, data["tile_ids"][diag_mask], days[diag_mask], seed=seed
    )
    perturb_after = run_perturbation_suite(
        dro_m.predict, X[diag_mask], y[diag_mask], feature_names, data["tile_ids"][diag_mask], days[diag_mask], seed=seed
    )
    jitter_before = brightness_jitter_sensitivity(erm_m.predict, X[diag_mask], feature_names)
    jitter_after = brightness_jitter_sensitivity(dro_m.predict, X[diag_mask], feature_names)

    return {
        "split_counts": {k: int(v.sum()) for k, v in splits.items() if k != "folds"},
        "n_env_groups": len(grp_names),
        "metrics_table": metrics_df,
        "simplicity_before_erm": simplicity_before,
        "simplicity_after_group_dro": simplicity_after,
        "perturb_before_erm": perturb_before,
        "perturb_after_group_dro": perturb_after,
        "brightness_jitter_before": jitter_before,
        "brightness_jitter_after": jitter_after,
        "locked_ind_r2": {
            "season_only": r2_score(y[diag_mask], season_m.predict(days[diag_mask])),
            "lightgbm_bands": r2_score(y[diag_mask], lgbm_m.predict(X[diag_mask])),
            "spectral_erm": r2_score(y[diag_mask], erm_pred_diag),
            "spectral_group_dro": r2_score(y[diag_mask], dro_pred_diag),
        },
    }
