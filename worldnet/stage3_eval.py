"""
Stage 3 (Dev Validation Only, 85 tiles, 5-fold >= 250 km spatial CV):
  1. Combined WorldNet winner (`narrow_no_land` = `narrow_24_48_96 + no_land_loss`) + `Model 1 Mix`
     (`0.5 * WorldNet + 0.5 * to_scale LightGBM`), seeded cleanly from Stage 2b checkpoints when attached.
  2. Ceteris-paribus Deep CORAL check (`narrow_no_land_coral`, identical seed & hyperparameters,
     changing only `coral_weight`: 0.0 vs >0.0), with pre-registered unit-independent variance & row
     thresholds (`min_region_rows=500`, `min_tiles=2`, `min_var_ratio=0.05`) and negative-transfer guard.
  3. Uncertainty calibration (`worldnet_logvar_uncal`, `conformal_mix_early_cal`, and Romano et al.
     `SplitCQRCalibrator`) evaluated by whole `tile_ids` against 80 +/- 2% & 95 +/- 1% gates.
  4. Shortcut/spectral probes (`blue_other_date`, `other_date`, `other_place`, `no_past_images`, `no_sun`),
     within-place vs cross-place R2, and 25/50/75/100% train-tile scaling curve to decide whether more
     training places are needed before the one-shot Locked India evaluation.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import gc
import os
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

from calibration.cqr import (
    QuantileTrainerConfig,
    SplitCQRCalibrator,
    _conformal_quantile,
    evaluate_coverage_with_bootstrap,
)
from domain_adapt.coral import negative_transfer_guard, per_region_bias_audit
from phase0.baselines import SeasonOnlyBaseline
from phase0.eval_protocol import paired_tile_block_bootstrap, r2_score
from phase0.splits import FIXED_UNSEEN_TEST_COUNTRIES, spatial_buffer_mask, temporal_split_mask
from worldnet.ablation_step2 import (
    STEP2_KEEP_REJECT_RULE,
    STEP2_VARIANTS,
    _run_one_fold_variant,
    _seed_input_checkpoints,
    paired_tile_bootstrap_mean6,
    predict_fold_cells,
)
from worldnet.architecture import GASES, HORIZONS_DAYS, SMALL_WIDTHS, from_scale, to_scale
from worldnet.cv import (
    _even_place_rows,
    _extract_lgbm_cell_matrix,
    worldnet_lgbm_feature_names,
)
from worldnet.dataset import compute_train_stats

STAGE3_CORAL_THRESHOLDS: dict[str, Any] = {
    "min_region_rows": 500,
    "min_tiles_per_region": 2,
    "min_var_ratio": 0.05,
    "max_allowed_region_drop": 0.03,
}

STAGE3_CQR_GATES: dict[float, float] = {
    0.80: 0.02,
    0.95: 0.01,
}


def build_stage3_variants(coral_weight: float = 0.5) -> list[dict[str, Any]]:
    by_name = {v["name"]: dict(v) for v in STEP2_VARIANTS}
    base = {**by_name["baseline"], "coral_weight": 0.0}
    narrow = {**by_name["narrow_24_48_96"], "coral_weight": 0.0}
    no_land = {**by_name["no_land_loss"], "coral_weight": 0.0}
    narrow_no_land = {
        "name": "narrow_no_land",
        "widths": (24, 48, 96),
        "lr": 1e-3,
        "batch_size": 16,
        "weight_decay": 0.05,
        "land_loss_weight": 0.0,
        "use_history": True,
        "shared_15_only": False,
        "coral_weight": 0.0,
    }
    narrow_no_land_coral = {
        **narrow_no_land,
        "name": "narrow_no_land_coral",
        "coral_weight": float(coral_weight),
    }
    return [base, narrow, no_land, narrow_no_land, narrow_no_land_coral]


def build_scaled_variants() -> list[dict[str, Any]]:
    """Variants for scaled (300-500 place) GPU evaluation: narrow_no_land + wider small_no_land."""
    narrow_no_land = build_stage3_variants(coral_weight=0.0)[3]
    small_no_land = {
        **narrow_no_land,
        "name": "small_no_land",
        "widths": SMALL_WIDTHS,
    }
    return [narrow_no_land, small_no_land]


def _mix_predictions(
    wn_scal: np.ndarray,
    lgb_scal: np.ndarray,
    wn_weight: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend WorldNet and LightGBM in `to_scale` space (matching Friend `score.py`), then unscale."""
    w = float(wn_weight)
    scal = np.where(
        np.isfinite(wn_scal) & np.isfinite(lgb_scal),
        w * wn_scal + (1.0 - w) * lgb_scal,
        np.where(np.isfinite(wn_scal), wn_scal, lgb_scal),
    ).astype(np.float32)
    scal = np.clip(scal, -12.0, 12.0)
    phys = from_scale(scal).astype(np.float32)
    return phys, scal


def _extract_lgbm_selected_rows(
    ds: dict[str, Any],
    scene_idx: np.ndarray,
    picked_valid_idx: np.ndarray | None = None,
    chunk_scenes: int = 512,
) -> np.ndarray:
    """
    Extract `(len(picked_valid_idx), 112)` float32 cell features in small scene chunks
    instead of allocating a multi-GB full `(len(scene_idx), 112, 20, 20)` matrix at once.
    When `picked_valid_idx` is None, returns all valid cells across `scene_idx`.
    """
    n_feats = len(worldnet_lgbm_feature_names())
    if len(scene_idx) == 0:
        return np.empty((0, n_feats), dtype=np.float32)

    if picked_valid_idx is None:
        total_valid = int((ds["C"][scene_idx] > 0).sum())
        out = np.empty((total_valid, n_feats), dtype=np.float32)
        pos = 0
        for s0 in range(0, len(scene_idx), chunk_scenes):
            c_idx = scene_idx[s0 : s0 + chunk_scenes]
            valid_c = ds["C"][c_idx] > 0
            x_c = np.moveaxis(_extract_lgbm_cell_matrix(ds, c_idx), 1, -1)[valid_c]
            n_c = len(x_c)
            out[pos : pos + n_c] = x_c
            pos += n_c
        return out

    pick = np.asarray(picked_valid_idx, dtype=np.int64)
    if len(pick) == 0:
        return np.empty((0, n_feats), dtype=np.float32)

    order = np.argsort(pick, kind="mergesort")
    pick_sorted = pick[order]
    out_sorted = np.empty((len(pick_sorted), n_feats), dtype=np.float32)

    valid_base = 0
    cursor = 0
    n_pick = len(pick_sorted)
    for s0 in range(0, len(scene_idx), chunk_scenes):
        if cursor >= n_pick:
            break
        c_idx = scene_idx[s0 : s0 + chunk_scenes]
        valid_c = ds["C"][c_idx] > 0
        n_valid_c = int(valid_c.sum())
        hi = valid_base + n_valid_c
        end = int(np.searchsorted(pick_sorted, hi, side="left"))
        if end > cursor:
            x_c = np.moveaxis(_extract_lgbm_cell_matrix(ds, c_idx), 1, -1)[valid_c]
            out_sorted[cursor:end] = x_c[pick_sorted[cursor:end] - valid_base]
            cursor = end
        valid_base = hi

    out = np.empty_like(out_sorted)
    out[order] = out_sorted
    return out


def _fit_lgbm_and_season_with_early(
    ds: dict[str, Any],
    kfolds: dict[str, Any],
    max_train_rows: int = 300_000,
    n_estimators: int = 250,
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Fit regularized `to_scale` LightGBM and `SeasonOnlyBaseline` strictly on `train_idx` per fold,
    returning OOF predictions on BOTH `val_idx` AND fold-disjoint `early_idx` (for leak-free Mix CQR).
    """
    import lightgbm as lgb

    oof_val_lgb_s, oof_val_sea_s = [], []
    early_lgb_s_by_fold: dict[int, np.ndarray] = {}
    early_y_s_by_fold: dict[int, np.ndarray] = {}

    for f_info in kfolds["folds"]:
        f = int(f_info["fold"])
        tr_idx = np.asarray(f_info["train_idx"], dtype=np.int64)
        es_idx = np.asarray(f_info["early_idx"], dtype=np.int64)
        va_idx = np.asarray(f_info["val_idx"], dtype=np.int64)

        valid_tr = ds["C"][tr_idx] > 0
        valid_va = ds["C"][va_idx] > 0
        Y_tr_phys = np.moveaxis(ds["Y"][tr_idx], (1, 2), (-2, -1))[valid_tr]
        Y_tr_scal = to_scale(Y_tr_phys.astype(np.float64), lib=np)
        place_tr = np.broadcast_to(ds["place"][tr_idx][:, None, None], valid_tr.shape)[valid_tr]
        days_tr = np.broadcast_to(ds["days"][tr_idx][:, None, None], valid_tr.shape)[valid_tr]
        days_va = np.broadcast_to(ds["days"][va_idx][:, None, None], valid_va.shape)[valid_va]

        # Precompute exact balanced picks for all 18 (gas, lead) heads so X_tr is extracted once in chunks
        picks: dict[tuple[int, int], np.ndarray] = {}
        ok_map: dict[tuple[int, int], np.ndarray] = {}
        all_picks: list[np.ndarray] = []
        for g_idx in range(3):
            for h_idx in range(6):
                y_s = Y_tr_scal[:, h_idx, g_idx]
                y_p = Y_tr_phys[:, h_idx, g_idx]
                ok = np.where(np.isfinite(y_s) & np.isfinite(y_p))[0]
                ok_map[(g_idx, h_idx)] = ok
                if len(ok) >= 20:
                    pk = _even_place_rows(place_tr, ok, max_train_rows, seed=seed + 100 * f + 10 * g_idx + h_idx)
                    picks[(g_idx, h_idx)] = pk
                    all_picks.append(pk)

        if all_picks:
            union_pick = np.unique(np.concatenate(all_picks))
            X_tr_union = _extract_lgbm_selected_rows(ds, tr_idx, picked_valid_idx=union_pick)
        else:
            union_pick = np.empty((0,), dtype=np.int64)
            X_tr_union = np.empty((0, len(worldnet_lgbm_feature_names())), dtype=np.float32)

        X_va = _extract_lgbm_selected_rows(ds, va_idx, picked_valid_idx=None)

        has_es = len(es_idx) > 0
        if has_es:
            valid_es = ds["C"][es_idx] > 0
            X_es = _extract_lgbm_selected_rows(ds, es_idx, picked_valid_idx=None)
            Y_es_phys = np.moveaxis(ds["Y"][es_idx], (1, 2), (-2, -1))[valid_es]
            early_y_s_by_fold[f] = to_scale(Y_es_phys.astype(np.float64), lib=np).astype(np.float32)
            pred_es_s = np.full((len(X_es), 6, 3), np.nan, dtype=np.float32)
        else:
            X_es = np.empty((0, X_va.shape[1]), dtype=np.float32)
            early_y_s_by_fold[f] = np.empty((0, 6, 3), dtype=np.float32)
            pred_es_s = np.empty((0, 6, 3), dtype=np.float32)

        pred_va_s = np.full((len(X_va), 6, 3), np.nan, dtype=np.float32)
        sea_va_p = np.full((len(X_va), 6, 3), np.nan, dtype=np.float32)

        for g_idx in range(3):
            for h_idx in range(6):
                ok = ok_map[(g_idx, h_idx)]
                if len(ok) < 20:
                    continue

                sb = SeasonOnlyBaseline().fit(days_tr[ok], Y_tr_phys[ok, h_idx, g_idx])
                sea_va_p[:, h_idx, g_idx] = sb.predict(days_va).astype(np.float32)

                pick = picks[(g_idx, h_idx)]
                pos_in_union = np.searchsorted(union_pick, pick)
                lo, hi = np.percentile(Y_tr_scal[pick, h_idx, g_idx], (0.2, 99.8))
                min_child = 300 if len(pick) >= 3000 else max(5, min(50, len(pick) // 10))
                mdl = lgb.LGBMRegressor(
                    n_estimators=n_estimators,
                    learning_rate=0.05,
                    num_leaves=47,
                    min_child_samples=min_child,
                    subsample=0.7,
                    subsample_freq=1,
                    colsample_bytree=0.5,
                    reg_lambda=5.0,
                    n_jobs=(1 if os.name == "nt" else 4),
                    random_state=seed + 37 * f + 17 * g_idx + h_idx,
                    verbose=-1,
                )
                mdl.fit(X_tr_union[pos_in_union], np.clip(Y_tr_scal[pick, h_idx, g_idx], lo, hi))
                pred_va_s[:, h_idx, g_idx] = mdl.predict(X_va).astype(np.float32)
                if has_es and len(X_es) > 0:
                    pred_es_s[:, h_idx, g_idx] = mdl.predict(X_es).astype(np.float32)

        del X_tr_union, X_va, X_es, Y_tr_phys, Y_tr_scal
        gc.collect()
        oof_val_lgb_s.append(pred_va_s)
        oof_val_sea_s.append(to_scale(sea_va_p.astype(np.float64), lib=np).astype(np.float32))
        early_lgb_s_by_fold[f] = pred_es_s

    lgb_s = np.concatenate(oof_val_lgb_s, axis=0)
    sea_s = np.concatenate(oof_val_sea_s, axis=0)
    return {
        "lgb_phys": from_scale(np.clip(lgb_s, -12.0, 12.0)).astype(np.float32),
        "lgb_scal": lgb_s,
        "sea_phys": from_scale(np.clip(sea_s, -12.0, 12.0)).astype(np.float32),
        "sea_scal": sea_s,
        "early_lgb_s_by_fold": early_lgb_s_by_fold,
        "early_y_s_by_fold": early_y_s_by_fold,
    }


def _evaluate_coral_ceteris_paribus(
    y_oof_phys: np.ndarray,
    y_oof_scal: np.ndarray,
    before_phys: np.ndarray,
    before_scal: np.ndarray,
    after_phys: np.ndarray,
    after_scal: np.ndarray,
    sea_phys: np.ndarray,
    sea_scal: np.ndarray,
    countries_oof: np.ndarray,
    tiles_oof: np.ndarray,
    n_boot: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate `narrow_no_land_coral` vs `narrow_no_land` across countries with unit-independent gates."""
    tile_df = pd.DataFrame({"region": countries_oof.astype(str), "tile": tiles_oof.astype(str)})
    tiles_per_reg = tile_df.groupby("region")["tile"].nunique().to_dict()

    summary_by_gas: dict[str, Any] = {}
    region_rows: list[dict[str, Any]] = []
    min_rows = int(STAGE3_CORAL_THRESHOLDS["min_region_rows"])
    min_tiles = int(STAGE3_CORAL_THRESHOLDS["min_tiles_per_region"])
    min_vr = float(STAGE3_CORAL_THRESHOLDS["min_var_ratio"])
    max_drop = float(STAGE3_CORAL_THRESHOLDS["max_allowed_region_drop"])

    for space_name, yt_arr, bp_arr, ap_arr, sp_arr in (
        ("physical", y_oof_phys, before_phys, after_phys, sea_phys),
        ("to_scale", y_oof_scal, before_scal, after_scal, sea_scal),
    ):
        for g_idx, g_name in enumerate(GASES):
            m6 = paired_tile_bootstrap_mean6(
                yt_arr[:, :, g_idx], ap_arr[:, :, g_idx], bp_arr[:, :, g_idx], tiles_oof, n_boot=n_boot, seed=seed + g_idx
            )
            # Check per-country bias on Lead 0 and Lead 30 combined (flattened valid cells across leads for stability)
            yt_flat = yt_arr[:, :, g_idx].reshape(-1)
            bp_flat = bp_arr[:, :, g_idx].reshape(-1)
            ap_flat = ap_arr[:, :, g_idx].reshape(-1)
            sp_flat = sp_arr[:, :, g_idx].reshape(-1)
            reg_flat = np.repeat(countries_oof, 6)

            aud_b = per_region_bias_audit(yt_flat, bp_flat, reg_flat, y_season=sp_flat, min_region_rows=min_rows, min_var_ratio=min_vr)
            aud_a = per_region_bias_audit(yt_flat, ap_flat, reg_flat, y_season=sp_flat, min_region_rows=min_rows, min_var_ratio=min_vr)
            # Enforce >= min_tiles_per_region so single-tile countries stay inconclusive
            for df_a in (aud_b, aud_a):
                if not df_a.empty:
                    df_a["inconclusive"] = df_a["inconclusive"] | (df_a["region"].map(tiles_per_reg).fillna(0) < min_tiles)

            guard = negative_transfer_guard(
                aud_b, aud_a, max_allowed_region_drop=max_drop, min_region_rows=min_rows, min_var_ratio=min_vr
            )
            # Require strict positive overall delta R2 + guard pass on valid regions
            adopt_valid_only = bool(
                np.isfinite(m6["delta_mean_r2"])
                and m6["delta_mean_r2"] > 0.0
                and np.isfinite(guard["worst_region_delta_r2"])
                and guard["worst_region_delta_r2"] >= -max_drop
                and not guard["inconclusive"]
            )
            summary_by_gas[f"{space_name}_{g_name}"] = {
                "mean6_before": round(m6["ref_mean_r2"], 4),
                "mean6_after": round(m6["mean_r2"], 4),
                "delta_mean6": round(m6["delta_mean_r2"], 4),
                "delta_ci_lo": round(m6["delta_lo"], 4),
                "delta_ci_hi": round(m6["delta_hi"], 4),
                "inconclusive": bool(guard["inconclusive"]),
                "inconclusive_regions": guard["inconclusive_regions"],
                "worst_region_delta_r2": round(float(guard["worst_region_delta_r2"]), 4)
                if np.isfinite(guard["worst_region_delta_r2"])
                else None,
                "adopt_coral": bool(guard["adopt_coral"] and adopt_valid_only),
            }
            for r in guard["per_region"]:
                region_rows.append(
                    {
                        "space": space_name,
                        "gas": g_name,
                        "n_tiles": int(tiles_per_reg.get(r["region"], 0)),
                        **r,
                    }
                )

    no2_ok = summary_by_gas.get("physical_NO2", {}).get("adopt_coral", False)
    co_ok = summary_by_gas.get("physical_CO", {}).get("adopt_coral", False)
    return {
        "thresholds": STAGE3_CORAL_THRESHOLDS,
        "summary_by_gas": summary_by_gas,
        "overall_adopt_coral": bool(no2_ok or co_ok),
    }, region_rows


def _score_uncertainty_method(
    mname: str,
    cov_dict: dict[float, tuple[np.ndarray, np.ndarray]],
    y_oof_phys: np.ndarray,
    y_oof_scal: np.ndarray,
    tiles_oof: np.ndarray,
    n_boot: int,
    seed: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for nominal, tol in STAGE3_CQR_GATES.items():
        lo_s, hi_s = cov_dict[nominal]
        lo_p = _unscale_bound_single(lo_s)
        hi_p = _unscale_bound_single(hi_s)
        for g_idx, g_name in enumerate(GASES):
            for h_idx, h_days in enumerate(HORIZONS_DAYS):
                ev_s = evaluate_coverage_with_bootstrap(
                    y_oof_scal[:, h_idx, g_idx], lo_s[:, h_idx, g_idx], hi_s[:, h_idx, g_idx],
                    tile_ids=tiles_oof, nominal=nominal, tol=tol, n_boot=n_boot, seed=seed,
                )
                ev_p = evaluate_coverage_with_bootstrap(
                    y_oof_phys[:, h_idx, g_idx], lo_p[:, h_idx, g_idx], hi_p[:, h_idx, g_idx],
                    tile_ids=tiles_oof, nominal=nominal, tol=tol, n_boot=n_boot, seed=seed,
                )
                rows.append(
                    {
                        "method": mname,
                        "gas": g_name,
                        "lead_days": int(h_days),
                        "nominal": float(nominal),
                        "emp_coverage": round(float(ev_s["empirical_coverage"]), 4),
                        "cov_ci_lo": round(float(ev_s["coverage_ci_lo"]), 4),
                        "cov_ci_hi": round(float(ev_s["coverage_ci_hi"]), 4),
                        "within_gate": bool(ev_s["within_tolerance_gate"]),
                        "mean_width_toscale": round(float(ev_s["mean_width"]), 4),
                        "mean_width_phys": round(float(ev_p["mean_width"]), 4),
                        "n_tiles": int(ev_s["n_tiles"]),
                    }
                )
        del lo_p, hi_p
        gc.collect()
    return rows


def _evaluate_uncertainty_suite(
    ds: dict[str, Any],
    kfolds: dict[str, Any],
    y_oof_phys: np.ndarray,
    y_oof_scal: np.ndarray,
    tiles_oof: np.ndarray,
    wn_oof_scal: np.ndarray,
    wn_oof_sigma_scal: np.ndarray,
    mix_oof_scal: np.ndarray,
    early_wn_scal_by_fold: dict[int, np.ndarray],
    early_wn_sig_by_fold: dict[int, np.ndarray],
    early_lgb_scal_by_fold: dict[int, np.ndarray],
    early_y_scal_by_fold: dict[int, np.ndarray],
    run_split_cqr: bool = True,
    max_cqr_rows: int = 120_000,
    cqr_epochs: int = 25,
    n_boot: int = 500,
    seed: int = 2026,
    cpu_only: bool = False,
) -> list[dict[str, Any]]:
    """
    Compare 3 uncertainty methods sequentially across `[0, 5, 15, 30, 60, 120]` d x 3 gases
    using whole-tile bootstrap while keeping peak memory minimal:
      1. `worldnet_logvar_uncal`: raw Gaussian +/- z * sigma_scal from `narrow_no_land`
      2. `conformal_mix_early_cal`: Split normalized conformal around `Model 1 Mix` calibrated on disjoint `early_idx` tiles
      3. `split_cqr_quantilenet`: Romano et al. (2019) `SplitCQRCalibrator` pinball-loss QuantileNet + tile-grouped I2 split
    """
    rows: list[dict[str, Any]] = []
    z_map = {0.80: 1.28155, 0.95: 1.95996}

    # 1: worldnet_logvar_uncal (scored & freed before allocating conformal/CQR arrays)
    print("[Uncertainty] Evaluating worldnet_logvar_uncal...", flush=True)
    sig_uncal = np.clip(wn_oof_sigma_scal, 0.05, 10.0)
    rows.extend(
        _score_uncertainty_method(
            "worldnet_logvar_uncal",
            {
                0.80: (wn_oof_scal - z_map[0.80] * sig_uncal, wn_oof_scal + z_map[0.80] * sig_uncal),
                0.95: (wn_oof_scal - z_map[0.95] * sig_uncal, wn_oof_scal + z_map[0.95] * sig_uncal),
            },
            y_oof_phys,
            y_oof_scal,
            tiles_oof,
            n_boot,
            seed,
        )
    )
    del sig_uncal
    gc.collect()

    # 2: conformal_mix_early_cal (scored & freed before SplitCQRCalibrator)
    print("[Uncertainty] Evaluating conformal_mix_early_cal...", flush=True)
    mix_lo_80 = np.full_like(mix_oof_scal, np.nan)
    mix_hi_80 = np.full_like(mix_oof_scal, np.nan)
    mix_lo_95 = np.full_like(mix_oof_scal, np.nan)
    mix_hi_95 = np.full_like(mix_oof_scal, np.nan)

    offset = 0
    for f_info in kfolds["folds"]:
        f = int(f_info["fold"])
        va_idx = np.asarray(f_info["val_idx"], dtype=np.int64)
        n_va = int((ds["C"][va_idx] > 0).sum())
        sl = slice(offset, offset + n_va)
        offset += n_va

        _, mix_early_s = _mix_predictions(early_wn_scal_by_fold[f], early_lgb_scal_by_fold[f])
        sig_early = np.clip(early_wn_sig_by_fold[f], 0.05, 10.0)
        sig_val = np.clip(wn_oof_sigma_scal[sl], 0.05, 10.0)
        y_early_s = early_y_scal_by_fold[f]

        for g_idx in range(3):
            for h_idx in range(6):
                ok = np.isfinite(y_early_s[:, h_idx, g_idx]) & np.isfinite(mix_early_s[:, h_idx, g_idx])
                if ok.sum() < 10:
                    q80, q95 = z_map[0.80], z_map[0.95]
                else:
                    scores = np.abs(y_early_s[ok, h_idx, g_idx] - mix_early_s[ok, h_idx, g_idx]) / sig_early[ok, h_idx, g_idx]
                    q80 = _conformal_quantile(scores, alpha=0.20)
                    q95 = _conformal_quantile(scores, alpha=0.05)
                mix_lo_80[sl, h_idx, g_idx] = mix_oof_scal[sl, h_idx, g_idx] - q80 * sig_val[:, h_idx, g_idx]
                mix_hi_80[sl, h_idx, g_idx] = mix_oof_scal[sl, h_idx, g_idx] + q80 * sig_val[:, h_idx, g_idx]
                mix_lo_95[sl, h_idx, g_idx] = mix_oof_scal[sl, h_idx, g_idx] - q95 * sig_val[:, h_idx, g_idx]
                mix_hi_95[sl, h_idx, g_idx] = mix_oof_scal[sl, h_idx, g_idx] + q95 * sig_val[:, h_idx, g_idx]

    rows.extend(
        _score_uncertainty_method(
            "conformal_mix_early_cal",
            {0.80: (mix_lo_80, mix_hi_80), 0.95: (mix_lo_95, mix_hi_95)},
            y_oof_phys,
            y_oof_scal,
            tiles_oof,
            n_boot,
            seed,
        )
    )
    del mix_lo_80, mix_hi_80, mix_lo_95, mix_hi_95
    gc.collect()

    # 3: Romano et al. SplitCQRCalibrator trained on sampled cell rows (`_extract_lgbm_selected_rows`)
    if run_split_cqr:
        print("[Uncertainty] Fitting & evaluating split_cqr_quantilenet...", flush=True)
        cqr_lo_80 = np.full_like(mix_oof_scal, np.nan)
        cqr_hi_80 = np.full_like(mix_oof_scal, np.nan)
        cqr_lo_95 = np.full_like(mix_oof_scal, np.nan)
        cqr_hi_95 = np.full_like(mix_oof_scal, np.nan)
        feat_names = worldnet_lgbm_feature_names()
        dev_id = None if (not cpu_only and torch.cuda.is_available()) else None

        offset = 0
        for f_info in kfolds["folds"]:
            f = int(f_info["fold"])
            dev_idx = np.sort(np.r_[np.asarray(f_info["train_idx"], dtype=np.int64), np.asarray(f_info["early_idx"], dtype=np.int64)])
            va_idx = np.asarray(f_info["val_idx"], dtype=np.int64)
            valid_dev = ds["C"][dev_idx] > 0
            Y_dev_s = to_scale(np.moveaxis(ds["Y"][dev_idx], (1, 2), (-2, -1))[valid_dev].astype(np.float64), lib=np).astype(np.float32)
            place_dev = np.broadcast_to(ds["place"][dev_idx][:, None, None], valid_dev.shape)[valid_dev]
            tiles_dev = np.broadcast_to(ds["tile_ids"][dev_idx][:, None, None], valid_dev.shape)[valid_dev]

            cqr_picks: dict[int, np.ndarray] = {}
            all_cqr_picks: list[np.ndarray] = []
            for g_idx in range(3):
                has_any = np.where(np.isfinite(Y_dev_s[:, :, g_idx]).any(axis=1))[0]
                if len(has_any) >= 40:
                    pk = _even_place_rows(place_dev, has_any, max_cqr_rows, seed=seed + 50 * f + g_idx)
                    cqr_picks[g_idx] = pk
                    all_cqr_picks.append(pk)

            if all_cqr_picks:
                union_pick = np.unique(np.concatenate(all_cqr_picks))
                X_dev_union = _extract_lgbm_selected_rows(ds, dev_idx, picked_valid_idx=union_pick)
            else:
                union_pick = np.empty((0,), dtype=np.int64)
                X_dev_union = np.empty((0, len(feat_names)), dtype=np.float32)

            X_va = _extract_lgbm_selected_rows(ds, va_idx, picked_valid_idx=None)
            n_va = len(X_va)
            sl = slice(offset, offset + n_va)
            offset += n_va

            for g_idx in range(3):
                if g_idx not in cqr_picks:
                    continue
                pick = cqr_picks[g_idx]
                pos_in_union = np.searchsorted(union_pick, pick)
                cfg = QuantileTrainerConfig(
                    hidden_dim=64,
                    dropout=0.05,
                    epochs=cqr_epochs,
                    batch_size=min(2048, max(32, len(pick) // 4)),
                    lr=3e-3,
                    weight_decay=1e-2,
                    use_amp=(not cpu_only and torch.cuda.is_available()),
                    device_id=(0 if (not cpu_only and torch.cuda.is_available()) else dev_id),
                    use_cosine_lr=True,
                    early_stopping=True,
                    eval_interval=5,
                    patience=10,
                    already_log_scaled=True,
                    seed=seed + 10 * f + g_idx,
                )
                cal = SplitCQRCalibrator(cfg).fit(
                    X_dev_union[pos_in_union],
                    Y_dev_s[pick, :, g_idx],
                    feature_names=feat_names,
                    tile_ids_dev=tiles_dev[pick],
                    cal_frac=0.25,
                )
                for h_idx in range(6):
                    iv80 = cal.predict_interval(X_va, horizon_idx=h_idx, nominal_coverage=0.80)
                    iv95 = cal.predict_interval(X_va, horizon_idx=h_idx, nominal_coverage=0.95)
                    cqr_lo_80[sl, h_idx, g_idx] = iv80.q_lo
                    cqr_hi_80[sl, h_idx, g_idx] = iv80.q_hi
                    cqr_lo_95[sl, h_idx, g_idx] = iv95.q_lo
                    cqr_hi_95[sl, h_idx, g_idx] = iv95.q_hi

            del X_dev_union, X_va, Y_dev_s, place_dev, tiles_dev
            gc.collect()
            print(f"[Uncertainty] SplitCQR fold {f} complete.", flush=True)

        rows.extend(
            _score_uncertainty_method(
                "split_cqr_quantilenet",
                {0.80: (cqr_lo_80, cqr_hi_80), 0.95: (cqr_lo_95, cqr_hi_95)},
                y_oof_phys,
                y_oof_scal,
                tiles_oof,
                n_boot,
                seed,
            )
        )
        del cqr_lo_80, cqr_hi_80, cqr_lo_95, cqr_hi_95
        gc.collect()

    return rows


def _unscale_bound_single(scal_arr: np.ndarray) -> np.ndarray:
    """Safely convert `(N, 6, 3)` to_scale interval bounds into monotonic physical gas units."""
    clipped = np.clip(scal_arr, -12.0, 12.0)
    out = from_scale(clipped)
    return np.where(np.isfinite(scal_arr), out, np.nan).astype(np.float32)


def _compute_within_vs_cross_place_r2(
    y_true: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    tiles_oof: np.ndarray,
    min_obs_per_tile: int = 40,
) -> list[dict[str, Any]]:
    """Measure per-tile temporal median R2 vs cross-place tile-mean R2 (mirrors Friend's table)."""
    rows: list[dict[str, Any]] = []
    u_tiles, inv = np.unique(tiles_oof, return_inverse=True)
    for mname, p_arr in preds_by_model.items():
        for g_idx, g_name in enumerate(GASES):
            for h_idx in (0, 3):  # Lead 0 d and Lead 30 d
                yt = y_true[:, h_idx, g_idx].astype(np.float64)
                yp = p_arr[:, h_idx, g_idx].astype(np.float64)
                ok = np.isfinite(yt) & np.isfinite(yp)
                per_tile_r2, mean_y, mean_p = [], [], []
                for ti in range(len(u_tiles)):
                    mk = (inv == ti) & ok
                    if mk.sum() < min_obs_per_tile:
                        continue
                    y_sub, p_sub = yt[mk], yp[mk]
                    if np.var(y_sub) <= 1e-12:
                        continue
                    per_tile_r2.append(r2_score(y_sub, p_sub))
                    mean_y.append(float(np.mean(y_sub)))
                    mean_p.append(float(np.mean(p_sub)))
                if len(per_tile_r2) >= 2:
                    r_arr = np.asarray(per_tile_r2, dtype=np.float64)
                    cross_r2 = r2_score(np.asarray(mean_y), np.asarray(mean_p))
                    rows.append(
                        {
                            "model": mname,
                            "gas": g_name,
                            "lead_days": int(HORIZONS_DAYS[h_idx]),
                            "n_tiles": int(len(r_arr)),
                            "within_tile_median_R2": round(float(np.nanmedian(r_arr)), 4),
                            "pct_tiles_positive": round(float(100.0 * np.mean(r_arr > 0.0)), 1),
                            "cross_tile_mean_R2": round(float(cross_r2), 4),
                        }
                    )
    return rows


def _run_train_tile_scaling_curve(
    ds: dict[str, Any],
    kfolds: dict[str, Any],
    fractions: Sequence[float] = (0.25, 0.50, 0.75, 1.00),
    max_train_rows: int = 300_000,
    n_estimators: int = 250,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """
    Evaluate `to_scale LightGBM` across sub-fractions of training tiles per fold (`25/50/75/100%`)
    at Leads `[0, 30]` d to measure whether more geographically diverse training places are needed.
    """
    import lightgbm as lgb

    target_leads = (0, 3)  # 0 d and 30 d
    rows: list[dict[str, Any]] = []

    for frac in fractions:
        oof_yt, oof_yp = [], []
        tile_counts = []
        for f_info in kfolds["folds"]:
            f = int(f_info["fold"])
            tr_tiles = sorted(f_info["train_tiles"])
            n_pick = max(2, int(round(float(frac) * len(tr_tiles)))) if len(tr_tiles) >= 2 else len(tr_tiles)
            rng = np.random.default_rng(seed + 900 + f)
            chosen_tiles = tr_tiles if frac >= 0.999 else sorted(rng.choice(tr_tiles, size=n_pick, replace=False).tolist())
            tile_counts.append(len(chosen_tiles))

            tr_idx = np.asarray(f_info["train_idx"], dtype=np.int64)
            tr_sub = tr_idx[np.isin(ds["tile_ids"][tr_idx], chosen_tiles)]
            va_idx = np.asarray(f_info["val_idx"], dtype=np.int64)

            valid_tr = ds["C"][tr_sub] > 0
            valid_va = ds["C"][va_idx] > 0
            X_tr = np.moveaxis(_extract_lgbm_cell_matrix(ds, tr_sub), 1, -1)[valid_tr]
            X_va = np.moveaxis(_extract_lgbm_cell_matrix(ds, va_idx), 1, -1)[valid_va]
            Y_tr_s = to_scale(np.moveaxis(ds["Y"][tr_sub], (1, 2), (-2, -1))[valid_tr].astype(np.float64), lib=np)
            Y_va_s = to_scale(np.moveaxis(ds["Y"][va_idx], (1, 2), (-2, -1))[valid_va].astype(np.float64), lib=np)
            place_tr = np.broadcast_to(ds["place"][tr_sub][:, None, None], valid_tr.shape)[valid_tr]

            pred_va_s = np.full((len(X_va), len(target_leads), 3), np.nan, dtype=np.float32)
            yt_sel_s = Y_va_s[:, target_leads, :]
            row_cap = max(500, int(round(max_train_rows * float(frac))))

            for g_idx in range(3):
                for li, h_idx in enumerate(target_leads):
                    y_s = Y_tr_s[:, h_idx, g_idx]
                    ok = np.where(np.isfinite(y_s))[0]
                    if len(ok) < 20:
                        continue
                    pick = _even_place_rows(place_tr, ok, row_cap, seed=seed + 100 * f + 10 * g_idx + h_idx)
                    lo, hi = np.percentile(y_s[pick], (0.2, 99.8))
                    min_child = 300 if len(pick) >= 3000 else max(5, min(50, len(pick) // 10))
                    mdl = lgb.LGBMRegressor(
                        n_estimators=n_estimators,
                        learning_rate=0.05,
                        num_leaves=47,
                        min_child_samples=min_child,
                        subsample=0.7,
                        subsample_freq=1,
                        colsample_bytree=0.5,
                        reg_lambda=5.0,
                        n_jobs=(1 if os.name == "nt" else 4),
                        random_state=seed + 37 * f + 17 * g_idx + h_idx,
                        verbose=-1,
                    )
                    mdl.fit(X_tr[pick], np.clip(y_s[pick], lo, hi))
                    pred_va_s[:, li, g_idx] = mdl.predict(X_va).astype(np.float32)

            oof_yt.append(yt_sel_s.astype(np.float32))
            oof_yp.append(pred_va_s)

        yt_all = np.concatenate(oof_yt, axis=0)
        yp_all = np.concatenate(oof_yp, axis=0)
        yt_p = _unscale_bound_single(yt_all)
        yp_p = _unscale_bound_single(yp_all)
        mean_tr_tiles = round(float(np.mean(tile_counts)), 1)
        for li, h_idx in enumerate(target_leads):
            for g_idx, g_name in enumerate(GASES):
                rows.append(
                    {
                        "train_tile_fraction": float(frac),
                        "mean_train_tiles_per_fold": mean_tr_tiles,
                        "gas": g_name,
                        "lead_days": int(HORIZONS_DAYS[h_idx]),
                        "R2_phys": round(r2_score(yt_p[:, li, g_idx], yp_p[:, li, g_idx]), 4),
                        "R2_toscale": round(r2_score(yt_all[:, li, g_idx], yp_all[:, li, g_idx]), 4),
                    }
                )
    return rows


def _export_stage3_audit_tables(
    ds: dict[str, Any],
    kfolds: dict[str, Any],
    out_path: Path,
    y_oof_phys: np.ndarray,
    oof_store: dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]],
    oof_scene_idx: np.ndarray,
    oof_cell_y: np.ndarray,
    oof_cell_x: np.ndarray,
    oof_fold: np.ndarray,
    max_pred_rows: int = 250_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Export Q12 audit artifacts (`tiles.csv`, `sample_metadata.csv.gz`, `predictions_sample.csv.gz`).

    Strict invariant: unseen test countries (`AUS, KOR, ARG, EGY, TUR`) only appear in `tiles.csv`
    as excluded status rows from tile metadata — no targets or predictions are ever evaluated on them.
    """
    out_path.mkdir(parents=True, exist_ok=True)
    days_arr = np.asarray(ds["days"], dtype=np.int64)
    c_arr = np.char.upper(np.asarray(ds["countries"], dtype=str))
    t_ids = np.asarray(ds["tile_ids"], dtype=str)
    places = np.asarray(ds["place"], dtype=np.int64)

    t_mask = temporal_split_mask(days_arr, dev_end_yyyymmdd=20241231)["is_dev"]
    is_unseen = np.isin(c_arr, list(FIXED_UNSEEN_TEST_COUNTRIES))
    near_unseen = spatial_buffer_mask(ds["lat"], ds["lon"], is_unseen, buffer_km=float(kfolds["buffer_km"]))

    val_fold_by_tile: dict[str, int] = {}
    val_scene_fold: list[tuple[int, int]] = []
    for fi in kfolds["folds"]:
        f_num = int(fi["fold"])
        for tname in fi["val_tiles"]:
            val_fold_by_tile[str(tname)] = f_num
        for s_i in fi["val_idx"]:
            val_scene_fold.append((int(s_i), f_num))

    # Count OOF valid cells per tile
    u_oof_tiles, u_oof_cnts = np.unique(t_ids[oof_scene_idx], return_counts=True)
    oof_cnt_map = {str(t): int(c) for t, c in zip(u_oof_tiles, u_oof_cnts)}

    # 1. tiles.csv (all non-IND tiles loaded in ds, with explicit exclusion/fold status)
    tile_rows: list[dict[str, Any]] = []
    for tm in ds.get("tile_meta", ()):
        p_id = int(tm["place"])
        tname = str(tm["tile"])
        sc_m = places == p_id
        d_sub = days_arr[sc_m]
        n_dev = int((sc_m & t_mask).sum())
        if tname in val_fold_by_tile:
            status = "eligible_dev"
            cv_fold = int(val_fold_by_tile[tname])
        elif bool(np.any(is_unseen[sc_m])):
            status = "excluded_unseen_test_country"
            cv_fold = -1
        elif bool(np.any(near_unseen[sc_m])):
            status = "excluded_buffer_near_unseen"
            cv_fold = -1
        else:
            status = "excluded_post2024_only"
            cv_fold = -1

        tile_rows.append(
            {
                "tile_id": tname,
                "place": p_id,
                "country": str(tm["country"]),
                "kind": str(tm["kind"]),
                "lat": round(float(tm["lat"]), 6),
                "lon": round(float(tm["lon"]), 6),
                "n_total_scenes": int(tm["n_dates"]),
                "n_dev_scenes": n_dev,
                "n_post2024_scenes": int(tm["n_dates"]) - n_dev,
                "min_day": int(d_sub.min()) if len(d_sub) else -1,
                "max_day": int(d_sub.max()) if len(d_sub) else -1,
                "status": status,
                "cv_val_fold": cv_fold,
                "n_oof_valid_cells": oof_cnt_map.get(tname, 0),
            }
        )
    tiles_path = out_path / "tiles.csv"
    pd.DataFrame(tile_rows).to_csv(tiles_path, index=False)

    # Precompute n_past_scenes per eligible scene index using days in same tile
    n_past_by_scene = np.zeros(len(days_arr), dtype=np.int32)
    for tm in ds.get("tile_meta", ()):
        sc_idx = np.where(places == int(tm["place"]))[0]
        if len(sc_idx) == 0:
            continue
        d_sc = days_arr[sc_idx]
        # sorted count of strictly earlier scenes on that tile
        for k_i, s_i in enumerate(sc_idx):
            n_past_by_scene[s_i] = int((d_sc < days_arr[s_i]).sum())

    # 2. sample_metadata.csv.gz (every eligible OOF dev scene, NEVER unseen test countries)
    scene_rows: list[dict[str, Any]] = []
    cutoff_2024 = dt.date(2024, 12, 31)
    for s_i, f_num in sorted(val_scene_fold, key=lambda x: (x[1], x[0])):
        d_int = int(days_arr[s_i])
        d_date = dt.date(d_int // 10000, (d_int % 10000) // 100, d_int % 100)
        c_grid = ds["C"][s_i]
        valid_c = c_grid > 0
        n_clear = int(valid_c.sum())
        row_s: dict[str, Any] = {
            "scene_idx": int(s_i),
            "tile_id": str(t_ids[s_i]),
            "country": str(c_arr[s_i]),
            "cv_val_fold": int(f_num),
            "day": d_int,
            "curve_tier": int(ds["curve_tier"][s_i]) if "curve_tier" in ds else -1,
            "fine_ok": bool(ds["fine_ok"][s_i]),
            "n_clear_cells": n_clear,
            "clear_frac": round(float(n_clear) / 400.0, 4),
            "n_past_scenes": int(n_past_by_scene[s_i]),
            "past_valid_frac": round(float(np.isfinite(ds["Hm"][s_i, 0][valid_c]).mean()) if n_clear > 0 else 0.0, 4),
        }
        for h_idx, h_days in enumerate(HORIZONS_DAYS):
            end_date = d_date + dt.timedelta(days=int(h_days) + 2)
            row_s[f"target_end_day_l{int(h_days)}"] = int(end_date.strftime("%Y%m%d"))
            row_s[f"crosses_2025_l{int(h_days)}"] = bool(end_date > cutoff_2024)
            for g_idx, g_name in enumerate(GASES):
                y_sub = ds["Y"][s_i, h_idx, g_idx][valid_c]
                row_s[f"n_valid_{g_name}_l{int(h_days)}"] = int(np.isfinite(y_sub).sum())
        scene_rows.append(row_s)

    samples_path = out_path / "sample_metadata.csv.gz"
    pd.DataFrame(scene_rows).to_csv(samples_path, index=False, compression="gzip")

    # 3. predictions_sample.csv.gz (all OOF cells if <= max_pred_rows, else stratified evenly per tile)
    n_oof = len(y_oof_phys)
    if n_oof <= max_pred_rows:
        pick = np.arange(n_oof, dtype=np.int64)
    else:
        rng = np.random.default_rng(seed)
        tile_oof = t_ids[oof_scene_idx]
        u_t = np.unique(tile_oof)
        per_t = max(1, max_pred_rows // max(1, len(u_t)))
        picks = []
        for tname in u_t:
            idx_t = np.where(tile_oof == tname)[0]
            if len(idx_t) <= per_t:
                picks.append(idx_t)
            else:
                picks.append(np.sort(rng.choice(idx_t, size=per_t, replace=False)))
        pick = np.sort(np.concatenate(picks))[:max_pred_rows]

    sc_pick = oof_scene_idx[pick]
    cy_pick = oof_cell_y[pick]
    cx_pick = oof_cell_x[pick]
    pred_df_data: dict[str, Any] = {
        "oof_row_idx": pick,
        "scene_idx": sc_pick,
        "tile_id": t_ids[sc_pick],
        "country": c_arr[sc_pick],
        "cv_val_fold": oof_fold[pick],
        "day": days_arr[sc_pick],
        "cell_y": cy_pick,
        "cell_x": cx_pick,
        "clear_px": ds["C"][sc_pick, cy_pick, cx_pick].astype(np.int16),
        "fine_ok": ds["fine_ok"][sc_pick].astype(bool),
        "n_past_scenes": n_past_by_scene[sc_pick],
    }
    for h_idx, h_days in enumerate(HORIZONS_DAYS):
        for g_idx, g_name in enumerate(GASES):
            pred_df_data[f"y_true_{g_name}_l{int(h_days)}"] = np.round(y_oof_phys[pick, h_idx, g_idx], 6)

    export_models = [
        m for m in ("season_only", "narrow_no_land", "small_no_land", "lightgbm_toscale_reg", "mix_narrow_no_land", "mix_two_nets")
        if m in oof_store
    ]
    for mname in export_models:
        p_phys_m = oof_store[mname][0]
        for h_idx, h_days in enumerate(HORIZONS_DAYS):
            for g_idx, g_name in enumerate(GASES):
                pred_df_data[f"pred_{mname}_{g_name}_l{int(h_days)}"] = np.round(p_phys_m[pick, h_idx, g_idx], 6)

    preds_path = out_path / "predictions_sample.csv.gz"
    pd.DataFrame(pred_df_data).to_csv(preds_path, index=False, compression="gzip")

    return {
        "tiles_csv": str(tiles_path),
        "n_tiles_rows": len(tile_rows),
        "sample_metadata_csv_gz": str(samples_path),
        "n_sample_metadata_scenes": len(scene_rows),
        "predictions_sample_csv_gz": str(preds_path),
        "n_prediction_rows_exported": int(len(pick)),
        "n_total_oof_rows": int(n_oof),
        "exported_models": export_models,
    }


def run_stage3_dev_suite(
    ds: dict[str, Any],
    kfolds: dict[str, Any],
    out_dir: str | Path,
    epochs: int = 30,
    patience: int = 6,
    coral_weight: float = 0.5,
    max_lgbm_rows: int = 300_000,
    lgbm_estimators: int = 250,
    max_cqr_rows: int = 120_000,
    cqr_epochs: int = 25,
    n_boot: int = 500,
    seed: int = 2026,
    cpu_only: bool = False,
    run_split_cqr: bool = True,
    run_scale_curve: bool = True,
    scaled_mode: bool = False,
    export_audit: bool = True,
    max_export_rows: int = 250_000,
) -> dict[str, Any]:
    """Run complete Stage 3 Dev Suite (or lean `--scaled-gpu` 300-place suite) on 5-fold >= 250 km dev CV."""
    t_suite0 = time.perf_counter()
    out_path = Path(out_dir)
    ckpt_dir = out_path / "checkpoints_step2"
    n_seeded = _seed_input_checkpoints(ckpt_dir)
    n_gpus = 0 if (cpu_only or not torch.cuda.is_available()) else torch.cuda.device_count()
    variants = build_scaled_variants() if scaled_mode else build_stage3_variants(coral_weight=coral_weight)

    # 1. Ground truth & fold slices
    y_phys_list, y_scal_list, tile_list, ctry_list, fold_cell_slices = [], [], [], [], []
    oof_sc_list, oof_cy_list, oof_cx_list, oof_f_list = [], [], [], []
    offset = 0
    for fi in kfolds["folds"]:
        f_num = int(fi["fold"])
        va_idx = np.asarray(fi["val_idx"], dtype=np.int64)
        valid_va = ds["C"][va_idx] > 0
        sc_loc, cy_loc, cx_loc = np.where(valid_va)
        yp = np.moveaxis(ds["Y"][va_idx], (1, 2), (-2, -1))[valid_va]
        ys = to_scale(yp.astype(np.float64), lib=np).astype(np.float32)
        t_va = np.broadcast_to(ds["tile_ids"][va_idx][:, None, None], valid_va.shape)[valid_va]
        c_va = np.broadcast_to(ds["countries"][va_idx][:, None, None], valid_va.shape)[valid_va]
        y_phys_list.append(yp)
        y_scal_list.append(ys)
        tile_list.append(t_va)
        ctry_list.append(c_va)
        oof_sc_list.append(va_idx[sc_loc].astype(np.int32))
        oof_cy_list.append(cy_loc.astype(np.uint8))
        oof_cx_list.append(cx_loc.astype(np.uint8))
        oof_f_list.append(np.full(len(yp), f_num, dtype=np.int8))
        fold_cell_slices.append((f_num, slice(offset, offset + len(yp))))
        offset += len(yp)

    y_oof_phys = np.concatenate(y_phys_list, axis=0)
    y_oof_scal = np.concatenate(y_scal_list, axis=0)
    tiles_oof = np.concatenate(tile_list, axis=0)
    countries_oof = np.concatenate(ctry_list, axis=0)
    oof_scene_idx = np.concatenate(oof_sc_list, axis=0)
    oof_cell_y = np.concatenate(oof_cy_list, axis=0)
    oof_cell_x = np.concatenate(oof_cx_list, axis=0)
    oof_fold = np.concatenate(oof_f_list, axis=0)
    del y_phys_list, y_scal_list, tile_list, ctry_list, oof_sc_list, oof_cy_list, oof_cx_list, oof_f_list

    # 2. Load/train WorldNet variants (seeded baseline/narrow/no_land + narrow_no_land + narrow_no_land_coral)
    oof_store: dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]] = {}
    ckpt_outputs: dict[str, dict[int, dict[str, Any]]] = {}
    loss_curve_rows: list[dict[str, Any]] = []
    total_device_s = 0.0

    for var in variants:
        vname = str(var["name"])
        t_v0 = time.perf_counter()
        print(f"[Stage3] Training/loading {vname} across {len(kfolds['folds'])} folds (n_gpus={n_gpus})...", flush=True)
        fold_out: dict[int, dict[str, Any]] = {}
        if n_gpus >= 2:
            with ThreadPoolExecutor(max_workers=2) as ex:
                futs = {
                    ex.submit(_run_one_fold_variant, ds, fi, var, epochs, patience, ckpt_dir, f"cuda:{i % 2}", seed): int(fi["fold"])
                    for i, fi in enumerate(kfolds["folds"])
                }
                for fut, f_num in futs.items():
                    fold_out[f_num] = fut.result()
        else:
            dev_str = "cuda:0" if n_gpus == 1 else "cpu"
            for fi in kfolds["folds"]:
                f_num = int(fi["fold"])
                fold_out[f_num] = _run_one_fold_variant(ds, fi, var, epochs, patience, ckpt_dir, dev_str, seed)

        for fi in kfolds["folds"]:
            f_num = int(fi["fold"])
            fo = fold_out[f_num]
            for h_row in fo.get("history", ()):
                loss_curve_rows.append(
                    {
                        "model": vname,
                        "fold": f_num,
                        "epoch": int(h_row["epoch"]),
                        "train_loss": round(float(h_row.get("train_loss", float("nan"))), 6),
                        "early_stop_norm_mse": round(float(h_row.get("early_stop_norm_mse", float("nan"))), 6),
                        "best_epoch": int(fo.get("best_epoch", 0)),
                    }
                )

        oof_p = np.concatenate([fold_out[int(fi["fold"])]["pred_phys_cells"] for fi in kfolds["folds"]], axis=0)
        oof_s = np.concatenate([fold_out[int(fi["fold"])]["pred_scal_cells"] for fi in kfolds["folds"]], axis=0)
        fold_s = sum(float(fold_out[int(fi["fold"])]["elapsed_s"]) for fi in kfolds["folds"])
        total_device_s += fold_s
        mean_ep = round(float(np.mean([fold_out[int(fi["fold"])]["best_epoch"] for fi in kfolds["folds"]])), 1)
        print(f"[Stage3] Finished {vname}: wall={time.perf_counter() - t_v0:.1f}s, mean_best_epoch={mean_ep}", flush=True)

        if vname == "narrow_no_land":
            # Keep only state_dicts + cached val sigma for Step 7; drop duplicate OOF cell arrays immediately
            ckpt_outputs[vname] = {
                int(fi["fold"]): {
                    "state_dict": fold_out[int(fi["fold"])]["state_dict"],
                    **(
                        {"pred_sigma_scal_cells": fold_out[int(fi["fold"])]["pred_sigma_scal_cells"]}
                        if "pred_sigma_scal_cells" in fold_out[int(fi["fold"])]
                        else {}
                    ),
                }
                for fi in kfolds["folds"]
            }
        del fold_out
        gc.collect()

        oof_store[vname] = (
            oof_p,
            oof_s,
            {
                "status": "OK",
                "wall_s": round(time.perf_counter() - t_v0, 2),
                "device_gpu_s": round(fold_s, 2),
                "mean_best_epoch": mean_ep,
            },
        )

    # 3. LightGBM + SeasonOnly across same 5 folds (plus early_idx predictions for Mix CQR)
    print("[Stage3] Fitting LightGBM + SeasonOnly across 5 folds...", flush=True)
    t_lgb0 = time.perf_counter()
    lgb_res = _fit_lgbm_and_season_with_early(ds, kfolds, max_train_rows=max_lgbm_rows, n_estimators=lgbm_estimators, seed=seed)
    oof_store["season_only"] = (
        lgb_res["sea_phys"],
        lgb_res["sea_scal"],
        {"status": "OK (CPU)", "wall_s": 0.0, "device_gpu_s": 0.0, "mean_best_epoch": 0.0},
    )
    oof_store["lightgbm_toscale_reg"] = (
        lgb_res["lgb_phys"],
        lgb_res["lgb_scal"],
        {"status": "OK (CPU)", "wall_s": round(time.perf_counter() - t_lgb0, 2), "device_gpu_s": 0.0, "mean_best_epoch": 0.0},
    )
    print(f"[Stage3] LightGBM complete in {time.perf_counter() - t_lgb0:.1f}s.", flush=True)

    # 4. Build Model 1 Mix blends in to_scale space
    lgb_s = lgb_res["lgb_scal"]
    if scaled_mode:
        mix_specs = [
            ("mix_narrow_no_land", oof_store["narrow_no_land"][1]),
            ("mix_small_no_land", oof_store["small_no_land"][1]),
            ("mix_two_nets", 0.5 * oof_store["narrow_no_land"][1] + 0.5 * oof_store["small_no_land"][1]),
        ]
    else:
        mix_specs = [
            ("mix_narrow", oof_store["narrow_24_48_96"][1]),
            ("mix_no_land", oof_store["no_land_loss"][1]),
            ("mix_narrow_no_land", oof_store["narrow_no_land"][1]),
            ("mix_narrow_no_land_coral", oof_store["narrow_no_land_coral"][1]),
            ("mix_two_nets", 0.5 * oof_store["narrow_24_48_96"][1] + 0.5 * oof_store["no_land_loss"][1]),
        ]
    for mix_name, net_s in mix_specs:
        mp, ms = _mix_predictions(net_s, lgb_s, wn_weight=0.5)
        oof_store[mix_name] = (mp, ms, {"status": "OK (Mix)", "wall_s": 0.0, "device_gpu_s": 0.0, "mean_best_epoch": 0.0})

    # 5. Summary & per-lead comparisons vs reference model
    print("[Stage3] Scoring summary & per-lead tile-bootstrapped tables...", flush=True)
    ref_name = "narrow_no_land" if scaled_mode else "baseline"
    base_phys, base_scal = oof_store[ref_name][0], oof_store[ref_name][1]
    narrow_phys, narrow_scal = oof_store["narrow_no_land"][0] if scaled_mode else oof_store["narrow_24_48_96"][0], oof_store["narrow_no_land"][1] if scaled_mode else oof_store["narrow_24_48_96"][1]
    summary_rows: list[dict[str, Any]] = []
    per_lead_rows: list[dict[str, Any]] = []

    ordered_models = (
        ["season_only", "narrow_no_land", "small_no_land", "lightgbm_toscale_reg", "mix_narrow_no_land", "mix_small_no_land", "mix_two_nets"]
        if scaled_mode
        else [
            "season_only",
            "baseline",
            "narrow_24_48_96",
            "no_land_loss",
            "narrow_no_land",
            "narrow_no_land_coral",
            "lightgbm_toscale_reg",
            "mix_narrow",
            "mix_no_land",
            "mix_narrow_no_land",
            "mix_narrow_no_land_coral",
            "mix_two_nets",
        ]
    )
    for mname in ordered_models:
        p_phys, p_scal, meta = oof_store[mname]
        row: dict[str, Any] = {
            "model": mname,
            "status": meta["status"],
            "wall_s": meta["wall_s"],
            "device_gpu_s": meta["device_gpu_s"],
            "mean_best_epoch": meta["mean_best_epoch"],
        }
        pass_gain, no_hurt = False, True
        for g_idx, g_name in enumerate(GASES):
            m6_p = paired_tile_bootstrap_mean6(y_oof_phys[:, :, g_idx], p_phys[:, :, g_idx], base_phys[:, :, g_idx], tiles_oof, n_boot=n_boot, seed=seed + g_idx)
            m6_s = paired_tile_bootstrap_mean6(y_oof_scal[:, :, g_idx], p_scal[:, :, g_idx], base_scal[:, :, g_idx], tiles_oof, n_boot=n_boot, seed=100 + g_idx)
            m6_vs_narrow = paired_tile_bootstrap_mean6(y_oof_phys[:, :, g_idx], p_phys[:, :, g_idx], narrow_phys[:, :, g_idx], tiles_oof, n_boot=n_boot, seed=200 + g_idx)

            pos_folds = 0
            for _, sl in fold_cell_slices:
                f_pm = np.nanmean([r2_score(y_oof_phys[sl, k, g_idx], p_phys[sl, k, g_idx]) for k in range(6)])
                f_pb = np.nanmean([r2_score(y_oof_phys[sl, k, g_idx], base_phys[sl, k, g_idx]) for k in range(6)])
                if np.isfinite(f_pm) and np.isfinite(f_pb) and f_pm > f_pb:
                    pos_folds += 1

            row[f"{g_name}_mean6_R2_phys"] = round(m6_p["mean_r2"], 4)
            row[f"{g_name}_delta_base_phys"] = round(m6_p["delta_mean_r2"], 4)
            row[f"{g_name}_ci_lo_phys"] = round(m6_p["delta_lo"], 4)
            row[f"{g_name}_ci_hi_phys"] = round(m6_p["delta_hi"], 4)
            row[f"{g_name}_delta_narrow_phys"] = round(m6_vs_narrow["delta_mean_r2"], 4)
            row[f"{g_name}_mean6_R2_toscale"] = round(m6_s["mean_r2"], 4)
            row[f"{g_name}_delta_base_toscale"] = round(m6_s["delta_mean_r2"], 4)
            row[f"{g_name}_pos_folds_phys"] = int(pos_folds)

            if mname not in ("season_only", ref_name, "lightgbm_toscale_reg"):
                if g_name in ("NO2", "CO") and (m6_p["delta_lo"] > 0.0 or (m6_p["delta_mean_r2"] >= STEP2_KEEP_REJECT_RULE["min_gain_if_not_95ci"] and pos_folds >= STEP2_KEEP_REJECT_RULE["min_positive_folds"])):
                    pass_gain = True
                if m6_p["delta_mean_r2"] < STEP2_KEEP_REJECT_RULE["max_other_gas_regression"] or m6_p["delta_lo"] < -0.05:
                    no_hurt = False

            for h_idx, h_days in enumerate(HORIZONS_DAYS):
                bp = paired_tile_block_bootstrap(y_oof_phys[:, h_idx, g_idx], p_phys[:, h_idx, g_idx], base_phys[:, h_idx, g_idx], tiles_oof, n_boot=n_boot, seed=seed)
                bs_ci = paired_tile_block_bootstrap(y_oof_scal[:, h_idx, g_idx], p_scal[:, h_idx, g_idx], base_scal[:, h_idx, g_idx], tiles_oof, n_boot=n_boot, seed=seed)
                per_lead_rows.append(
                    {
                        "model": mname,
                        "gas": g_name,
                        "lead_days": int(h_days),
                        "R2_phys": round(r2_score(y_oof_phys[:, h_idx, g_idx], p_phys[:, h_idx, g_idx]), 4),
                        "delta_vs_base_phys": round(bp["delta_r2"], 4),
                        "R2_toscale": round(r2_score(y_oof_scal[:, h_idx, g_idx], p_scal[:, h_idx, g_idx]), 4),
                        "delta_vs_base_toscale": round(bs_ci["delta_r2"], 4),
                    }
                )

        if mname in ("season_only", ref_name, "lightgbm_toscale_reg"):
            row["verdict"] = mname.upper()
        else:
            row["verdict"] = "KEEP" if (pass_gain and no_hurt) else "REJECT"
        summary_rows.append(row)

    # Write partial summary/per_lead/loss_curve outputs immediately so results are preserved early
    prefix_tmp = "scaled300" if scaled_mode else "stage3"
    out_path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(out_path / f"{prefix_tmp}_summary.csv", index=False)
    pd.DataFrame(per_lead_rows).to_csv(out_path / f"{prefix_tmp}_per_lead.csv", index=False)
    if loss_curve_rows:
        pd.DataFrame(loss_curve_rows).to_csv(out_path / f"{prefix_tmp}_loss_curves.csv", index=False)

    # Compute within_vs_cross_place now and run CORAL verdict before trimming oof_store
    within_cross_rows = _compute_within_vs_cross_place_r2(
        y_oof_scal,
        {
            "narrow_no_land": oof_store["narrow_no_land"][1],
            "lightgbm_toscale_reg": oof_store["lightgbm_toscale_reg"][1],
            "mix_narrow_no_land": oof_store["mix_narrow_no_land"][1],
        },
        tiles_oof=tiles_oof,
    )

    # 6. Ceteris-paribus CORAL verdict (`narrow_no_land_coral` vs `narrow_no_land`)
    if not scaled_mode and "narrow_no_land_coral" in oof_store:
        coral_eval, coral_region_rows = _evaluate_coral_ceteris_paribus(
            y_oof_phys=y_oof_phys,
            y_oof_scal=y_oof_scal,
            before_phys=oof_store["narrow_no_land"][0],
            before_scal=oof_store["narrow_no_land"][1],
            after_phys=oof_store["narrow_no_land_coral"][0],
            after_scal=oof_store["narrow_no_land_coral"][1],
            sea_phys=oof_store["season_only"][0],
            sea_scal=oof_store["season_only"][1],
            countries_oof=countries_oof,
            tiles_oof=tiles_oof,
            n_boot=n_boot,
            seed=seed,
        )
    else:
        coral_eval = {"overall_adopt_coral": False, "skipped_scaled_mode": bool(scaled_mode)}
        coral_region_rows = []

    # Export Q12 audit metadata & row-level OOF predictions before freeing oof_store
    audit_exports: dict[str, Any] = {}
    if export_audit:
        audit_exports = _export_stage3_audit_tables(
            ds=ds,
            kfolds=kfolds,
            out_path=out_path,
            y_oof_phys=y_oof_phys,
            oof_store=oof_store,
            oof_scene_idx=oof_scene_idx,
            oof_cell_y=oof_cell_y,
            oof_cell_x=oof_cell_x,
            oof_fold=oof_fold,
            max_pred_rows=max_export_rows,
            seed=seed,
        )

    # Keep only the 3 arrays still needed by Steps 7 & 8, freeing ~3.5-4.5 GB before SplitCQR
    tot_p = oof_store["narrow_no_land"][0]
    wn_oof_scal = oof_store["narrow_no_land"][1]
    mix_oof_scal = oof_store["mix_narrow_no_land"][1]
    del oof_store, base_phys, base_scal, narrow_phys, narrow_scal, p_phys, p_scal, lgb_s
    for k_drop in ("lgb_phys", "lgb_scal", "sea_phys", "sea_scal"):
        lgb_res.pop(k_drop, None)
    gc.collect()

    # 7. Predict early_idx + val_idx log_var & stream shortcut probes one at a time on `narrow_no_land`
    print("[Stage3] Running early_idx sigma & streaming shortcut probes...", flush=True)
    nnl_var = [v for v in variants if v["name"] == "narrow_no_land"][0]
    dev_infer = "cuda:0" if n_gpus >= 1 else "cpu"
    early_wn_s, early_wn_sig, val_wn_sig_list = {}, {}, []
    probe_names = ("total", "land_only", "no_past_images", "other_date", "blue_other_date", "other_place", "no_sun")

    st_full_by_fold: dict[int, dict[str, Any]] = {}
    for fi in kfolds["folds"]:
        f = int(fi["fold"])
        tr_idx = np.asarray(fi["train_idx"], dtype=np.int64)
        es_idx = np.asarray(fi["early_idx"], dtype=np.int64)
        va_idx = np.asarray(fi["val_idx"], dtype=np.int64)
        sd_fold = ckpt_outputs["narrow_no_land"][f]["state_dict"]
        st_full = compute_train_stats(ds, tr_idx, dev_infer)
        st_full_by_fold[f] = st_full

        if "pred_sigma_scal_cells" in ckpt_outputs["narrow_no_land"][f]:
            val_wn_sig_list.append(ckpt_outputs["narrow_no_land"][f].pop("pred_sigma_scal_cells"))
        else:
            _, _, val_sig = predict_fold_cells(ds, tr_idx, va_idx, sd_fold, nnl_var, device=dev_infer, probe="total", seed=seed + f, st_full=st_full)
            val_wn_sig_list.append(val_sig)

        if len(es_idx) > 0:
            _, es_s, es_sig = predict_fold_cells(ds, tr_idx, es_idx, sd_fold, nnl_var, device=dev_infer, probe="total", seed=seed + f, st_full=st_full)
            early_wn_s[f], early_wn_sig[f] = es_s, es_sig
        else:
            early_wn_s[f] = np.empty((0, 6, 3), dtype=np.float32)
            early_wn_sig[f] = np.empty((0, 6, 3), dtype=np.float32)

    wn_oof_sig = np.concatenate(val_wn_sig_list, axis=0)
    del val_wn_sig_list
    gc.collect()

    probe_rows: list[dict[str, Any]] = []
    tot_r2 = {
        h_idx: [r2_score(y_oof_phys[:, h_idx, g_idx], tot_p[:, h_idx, g_idx]) for g_idx in range(3)]
        for h_idx in (0, 3)
    }
    for pname in probe_names:
        if pname == "total":
            p_arr = tot_p
        else:
            chunks = []
            for fi in kfolds["folds"]:
                f = int(fi["fold"])
                tr_idx = np.asarray(fi["train_idx"], dtype=np.int64)
                va_idx = np.asarray(fi["val_idx"], dtype=np.int64)
                pp, _, _ = predict_fold_cells(
                    ds, tr_idx, va_idx, ckpt_outputs["narrow_no_land"][f]["state_dict"],
                    nnl_var, device=dev_infer, probe=pname, seed=seed + f, st_full=st_full_by_fold[f],
                )
                chunks.append(pp)
            p_arr = np.concatenate(chunks, axis=0)
            del chunks

        for h_idx in (0, 3):  # Lead 0 d and Lead 30 d
            row_pr: dict[str, Any] = {"probe": pname, "lead_days": int(HORIZONS_DAYS[h_idx])}
            for g_idx, g_name in enumerate(GASES):
                r_val = r2_score(y_oof_phys[:, h_idx, g_idx], p_arr[:, h_idx, g_idx])
                r_tot = tot_r2[h_idx][g_idx]
                row_pr[f"{g_name}_R2_phys"] = round(r_val, 4)
                row_pr[f"{g_name}_delta_vs_total"] = round(r_val - r_tot, 4) if (np.isfinite(r_val) and np.isfinite(r_tot)) else None
            probe_rows.append(row_pr)
        if pname != "total":
            del p_arr
            gc.collect()

    del tot_p, ckpt_outputs, st_full_by_fold
    gc.collect()

    # 8. Uncertainty calibration suite (80 +/- 2%, 95 +/- 1%, tile-bootstrapped)
    cqr_rows = _evaluate_uncertainty_suite(
        ds=ds,
        kfolds=kfolds,
        y_oof_phys=y_oof_phys,
        y_oof_scal=y_oof_scal,
        tiles_oof=tiles_oof,
        wn_oof_scal=wn_oof_scal,
        wn_oof_sigma_scal=wn_oof_sig,
        mix_oof_scal=mix_oof_scal,
        early_wn_scal_by_fold=early_wn_s,
        early_wn_sig_by_fold=early_wn_sig,
        early_lgb_scal_by_fold=lgb_res["early_lgb_s_by_fold"],
        early_y_scal_by_fold=lgb_res["early_y_s_by_fold"],
        run_split_cqr=run_split_cqr,
        max_cqr_rows=max_cqr_rows,
        cqr_epochs=cqr_epochs,
        n_boot=n_boot,
        seed=seed,
        cpu_only=cpu_only,
    )

    # 9. Optional 25/50/75/100% tile-scaling curve
    scale_curve_rows = (
        _run_train_tile_scaling_curve(ds, kfolds, max_train_rows=max_lgbm_rows, n_estimators=lgbm_estimators, seed=seed)
        if run_scale_curve
        else []
    )

    return {
        "mode": "scaled_300p_dev" if scaled_mode else "stage3_combined_mix_coral_cqr_dev",
        "n_eligible_tiles": int(kfolds["n_eligible_tiles"]),
        "checkpoints_seeded_from_input": int(n_seeded),
        "actual_device_gpu_hours": round(total_device_s / 3600.0, 4),
        "total_wall_s": round(time.perf_counter() - t_suite0, 2),
        "summary_table": summary_rows,
        "per_lead_table": per_lead_rows,
        "training_loss_curves": loss_curve_rows,
        "coral_evaluation": coral_eval,
        "coral_region_rows": coral_region_rows,
        "cqr_coverage_table": cqr_rows,
        "shortcut_probes": probe_rows,
        "within_vs_cross_place": within_cross_rows,
        "train_tile_scaling_curve": scale_curve_rows,
        "audit_exports": audit_exports,
    }
