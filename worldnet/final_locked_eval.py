"""
One-shot Final Evaluation on Locked India (`IND` & Tamil Nadu `kind == "TN"`, plus forward `>= 2025` split).

Strict scientific invariants:
  - ZERO India rows ever enter training, normalization (`compute_train_stats`), target clipping,
    LightGBM fitting, early stopping, or conformal calibration.
  - All 5 frozen dev fold checkpoints (`train_idx` & `early_idx` from `< 2025` clean dev pool)
    are ensembled over Locked India tiles, evaluated against `SeasonOnlyBaseline` with 95%
    whole-tile block bootstrap CIs in BOTH `physical` and `to_scale` spaces.
"""
from __future__ import annotations

import datetime as dt
import gc
import glob
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

from calibration.cqr import (
    QuantileTrainerConfig,
    SplitCQRCalibrator,
    _conformal_quantile,
    evaluate_coverage_with_bootstrap,
)
from phase0.baselines import SeasonOnlyBaseline
from phase0.eval_protocol import paired_tile_block_bootstrap, r2_score
from phase0.splits import label_cutoff_rule_dict
from worldnet.ablation_step2 import (
    STEP2_VARIANTS,
    build_checkpoint_signature,
    load_verified_checkpoint,
    predict_fold_cells,
)
from worldnet.architecture import GASES, HORIZONS_DAYS, from_scale, to_scale
from worldnet.cv import (
    _even_place_rows,
    audit_missing_labels_by_gas_and_lead,
    extract_solar_date_scene_matrix,
    geodesic_distance_km,
    worldnet_lgbm_feature_names,
)
from worldnet.dataset import compute_train_stats
from worldnet.stage3_eval import (
    STAGE3_CQR_GATES,
    _compute_within_vs_cross_place_r2,
    _extract_lgbm_selected_rows,
    _fit_and_apply_early_cal_blend,
    _mix_predictions,
    _unscale_bound_single,
    build_stage3_variants,
)


def resolve_variant_spec(variant_name: str, coral_weight: float = 0.5) -> dict[str, Any]:
    all_v = {v["name"]: dict(v) for v in STEP2_VARIANTS + build_stage3_variants(coral_weight=coral_weight)}
    if variant_name not in all_v:
        raise ValueError(f"Unknown WorldNet variant '{variant_name}'. Choices: {sorted(all_v)}")
    return all_v[variant_name]


def _find_fold_checkpoints(
    variant_name: str,
    checkpoint_dirs: list[str] | None = None,
    scale_name: str = "scale_all",
) -> dict[int, Path]:
    roots = list(checkpoint_dirs or [])
    if os.path.isdir("/kaggle/input"):
        roots.append("/kaggle/input")
    if os.path.isdir("/kaggle/working"):
        roots.append("/kaggle/working")
    found: dict[int, Path] = {}
    for root in roots:
        for f in range(5):
            if f in found:
                continue
            # Prefer exact checkpoints_{scale_name} directory first when present
            preferred = sorted(glob.glob(os.path.join(root, "**", f"checkpoints_{scale_name}", f"{variant_name}_fold{f}.pt"), recursive=True))
            matches = preferred or sorted(glob.glob(os.path.join(root, "**", f"{variant_name}_fold{f}.pt"), recursive=True))
            if matches:
                found[f] = Path(matches[0])
    return found


def evaluate_locked_india(
    ds_dev: dict[str, Any],
    ds_india: dict[str, Any],
    kfolds: dict[str, Any],
    variant_name: str = "narrow_no_land",
    wn_weight_in_mix: float = 0.5,
    coral_weight: float = 0.5,
    checkpoint_dirs: list[str] | None = None,
    max_lgbm_rows: int = 300_000,
    lgbm_estimators: int = 250,
    run_split_cqr: bool = True,
    max_cqr_rows: int = 120_000,
    cqr_epochs: int = 25,
    n_boot: int = 500,
    seed: int = 2026,
    cpu_only: bool = False,
    verify_checkpoints: bool = False,
    verify_commit_hash: str | None = None,
    scale_name: str = "scale_all",
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run final one-shot evaluation on strictly locked `IND` & Tamil Nadu (`kind == 'TN'`)."""
    t0 = time.perf_counter()
    import lightgbm as lgb

    # Strict separation checks
    if np.any(np.char.upper(np.asarray(ds_dev["countries"], dtype=str)) == "IND"):
        raise RuntimeError("ds_dev contains IND rows — refuse to evaluate.")
    if not np.all(np.char.upper(np.asarray(ds_india["countries"], dtype=str)) == "IND"):
        raise RuntimeError("ds_india contains non-IND rows — refuse to evaluate.")
    overlap_tiles = set(ds_dev["tile_ids"].tolist()) & set(ds_india["tile_ids"].tolist())
    if overlap_tiles:
        raise RuntimeError(f"Tile overlap between dev and locked IND: {sorted(overlap_tiles)[:5]}")

    dev_str = "cuda:0" if (not cpu_only and torch.cuda.is_available()) else "cpu"
    variant = resolve_variant_spec(variant_name, coral_weight=coral_weight)
    ckpt_map = _find_fold_checkpoints(variant_name, checkpoint_dirs=checkpoint_dirs, scale_name=scale_name)
    if len(ckpt_map) != len(kfolds["folds"]):
        raise FileNotFoundError(
            f"Expected {len(kfolds['folds'])} checkpoints for '{variant_name}', found {sorted(ckpt_map)}."
        )

    # Distance audit strictly over eligible dev tiles actually used in kfolds vs unique India tiles
    used_dev_tiles = sorted(
        {str(t) for fi in kfolds["folds"] for k in ("train_tiles", "early_tiles", "val_tiles") for t in fi[k]}
    )
    meta_by_tile = {str(m["tile"]): m for m in ds_dev["tile_meta"]}
    d_lat = [float(meta_by_tile[t]["lat"]) for t in used_dev_tiles if t in meta_by_tile]
    d_lon = [float(meta_by_tile[t]["lon"]) for t in used_dev_tiles if t in meta_by_tile]
    i_lat = [float(m["lat"]) for m in ds_india["tile_meta"]]
    i_lon = [float(m["lon"]) for m in ds_india["tile_meta"]]
    d_mat = geodesic_distance_km(np.asarray(d_lat), np.asarray(d_lon), np.asarray(i_lat), np.asarray(i_lon))
    min_dev_to_ind_km = float(np.min(d_mat))

    # India ground truth arrays over all valid sub-cells (C > 0), extracted in chunks (OOM-free)
    ind_idx = np.arange(len(ds_india["X"]), dtype=np.int64)
    valid_ind = ds_india["C"] > 0
    X_ind_lgbm = _extract_lgbm_selected_rows(ds_india, ind_idx, picked_valid_idx=None, chunk_scenes=256)
    sc_ind, cy_ind, cx_ind = np.where(valid_ind)
    X_ind_sd = extract_solar_date_scene_matrix(ds_india, ind_idx)[sc_ind]
    Y_ind_phys = np.moveaxis(ds_india["Y"], (1, 2), (-2, -1))[valid_ind]
    Y_ind_scal = to_scale(Y_ind_phys.astype(np.float64), lib=np).astype(np.float32)

    tiles_ind = np.broadcast_to(ds_india["tile_ids"][:, None, None], valid_ind.shape)[valid_ind]
    kinds_ind = np.broadcast_to(ds_india["kinds"][:, None, None], valid_ind.shape)[valid_ind]
    days_ind = np.broadcast_to(ds_india["days"][:, None, None], valid_ind.shape)[valid_ind]

    n_ind_cells = len(Y_ind_phys)
    n_folds = len(kfolds["folds"])
    wn_ind_scal_acc = np.zeros((n_ind_cells, 6, 3), dtype=np.float64)
    wn_ind_sig_acc = np.zeros((n_ind_cells, 6, 3), dtype=np.float64)
    lgb_ind_scal_acc = np.zeros((n_ind_cells, 6, 3), dtype=np.float64)
    sd_ind_scal_acc = np.zeros((n_ind_cells, 6, 3), dtype=np.float64)
    sea_ind_phys_acc = np.zeros((n_ind_cells, 6, 3), dtype=np.float64)
    cal_ind_phys_acc = np.zeros((n_ind_cells, 6, 3), dtype=np.float64)
    cal_ind_scal_acc = np.zeros((n_ind_cells, 6, 3), dtype=np.float64)
    q80_folds = np.zeros((n_folds, 6, 3), dtype=np.float64)
    q95_folds = np.zeros((n_folds, 6, 3), dtype=np.float64)

    probe_names = ("total", "land_only", "no_past_images", "other_date", "blue_other_date", "other_place", "no_sun")
    probe_ind_scal_acc = {p: np.zeros((n_ind_cells, 6, 3), dtype=np.float64) for p in probe_names}

    label_rule = label_cutoff_rule_dict(dt.date(2024, 12, 31))
    for fi_pos, fi in enumerate(kfolds["folds"]):
        f = int(fi["fold"])
        tr_idx = np.asarray(fi["train_idx"], dtype=np.int64)
        es_idx = np.asarray(fi["early_idx"], dtype=np.int64)
        if verify_checkpoints:
            commit_req = verify_commit_hash or ds_dev.get("expected_commit_hash") or "unknown"
            exp_sig = build_checkpoint_signature(fi, variant, scale_name, label_rule, commit_req, seed)
            saved = load_verified_checkpoint(ckpt_map[f], exp_sig)
        else:
            saved = torch.load(ckpt_map[f], map_location="cpu", weights_only=False)
        sd = saved["state_dict"]
        st_full = compute_train_stats(ds_dev, tr_idx, dev_str)

        # WorldNet inference + probes on Locked India using strictly dev train stats
        for pname in probe_names:
            _, p_s, p_sig = predict_fold_cells(
                ds=ds_india,
                tr_idx=np.empty(0, dtype=np.int64),
                eval_idx=ind_idx,
                state_dict=sd,
                variant=variant,
                device=dev_str,
                batch_size=24,
                probe=pname,
                seed=seed + f,
                st_full=st_full,
            )
            probe_ind_scal_acc[pname] += p_s / float(n_folds)
            if pname == "total":
                wn_ind_scal_acc += p_s / float(n_folds)
                wn_ind_sig_acc += p_sig / float(n_folds)
                fold_wn_ind_s = p_s

        # WorldNet inference on strictly dev `early_idx` for leak-free Mix CQR & early calibration
        if len(es_idx) > 0:
            _, es_wn_s, es_sig_s = predict_fold_cells(
                ds=ds_dev, tr_idx=tr_idx, eval_idx=es_idx, state_dict=sd, variant=variant,
                device=dev_str, batch_size=24, probe="total", seed=seed + f, st_full=st_full,
            )
        else:
            es_wn_s = es_sig_s = np.empty((0, 6, 3), dtype=np.float32)

        # LightGBM, Solar+Date LGBM, & SeasonOnly fit strictly on dev `tr_idx` (chunked OOM-free extraction)
        valid_tr = ds_dev["C"][tr_idx] > 0
        Y_tr_p = np.moveaxis(ds_dev["Y"][tr_idx], (1, 2), (-2, -1))[valid_tr]
        Y_tr_s = to_scale(Y_tr_p.astype(np.float64), lib=np)
        place_tr = np.broadcast_to(ds_dev["place"][tr_idx][:, None, None], valid_tr.shape)[valid_tr]
        days_tr = np.broadcast_to(ds_dev["days"][tr_idx][:, None, None], valid_tr.shape)[valid_tr]
        sc_tr_pos, _, _ = np.where(valid_tr)
        X_tr_sd_all = extract_solar_date_scene_matrix(ds_dev, tr_idx)[sc_tr_pos]

        picks_f: dict[tuple[int, int], np.ndarray] = {}
        ok_f: dict[tuple[int, int], np.ndarray] = {}
        all_picks_f: list[np.ndarray] = []
        for g_idx in range(3):
            for h_idx in range(6):
                y_s = Y_tr_s[:, h_idx, g_idx]
                y_p = Y_tr_p[:, h_idx, g_idx]
                ok = np.where(np.isfinite(y_s) & np.isfinite(y_p))[0]
                ok_f[(g_idx, h_idx)] = ok
                if len(ok) >= 20:
                    pk = _even_place_rows(place_tr, ok, max_lgbm_rows, seed=seed + 100 * f + 10 * g_idx + h_idx)
                    picks_f[(g_idx, h_idx)] = pk
                    all_picks_f.append(pk)

        if all_picks_f:
            union_pk = np.unique(np.concatenate(all_picks_f))
            X_tr_union = _extract_lgbm_selected_rows(ds_dev, tr_idx, picked_valid_idx=union_pk, chunk_scenes=256)
        else:
            union_pk = np.empty((0,), dtype=np.int64)
            X_tr_union = np.empty((0, X_ind_lgbm.shape[1]), dtype=np.float32)

        if len(es_idx) > 0:
            valid_es = ds_dev["C"][es_idx] > 0
            X_es = _extract_lgbm_selected_rows(ds_dev, es_idx, picked_valid_idx=None, chunk_scenes=256)
            sc_es_pos, _, _ = np.where(valid_es)
            X_es_sd = extract_solar_date_scene_matrix(ds_dev, es_idx)[sc_es_pos]
            Y_es_s = to_scale(np.moveaxis(ds_dev["Y"][es_idx], (1, 2), (-2, -1))[valid_es].astype(np.float64), lib=np)
            pred_es_lgb_s = np.full((len(X_es), 6, 3), np.nan, dtype=np.float32)
            pred_es_sd_s = np.full((len(X_es), 6, 3), np.nan, dtype=np.float32)
        else:
            X_es = np.empty((0, X_ind_lgbm.shape[1]), dtype=np.float32)
            X_es_sd = np.empty((0, X_ind_sd.shape[1]), dtype=np.float32)
            Y_es_s = pred_es_lgb_s = pred_es_sd_s = np.empty((0, 6, 3), dtype=np.float32)

        fold_lgb_ind_s = np.zeros((n_ind_cells, 6, 3), dtype=np.float32)
        fold_sd_ind_s = np.zeros((n_ind_cells, 6, 3), dtype=np.float32)
        is_large_lgb = int(lgbm_estimators) >= 400
        for g_idx in range(3):
            for h_idx in range(6):
                ok = ok_f[(g_idx, h_idx)]
                if len(ok) < 20:
                    continue
                y_s = Y_tr_s[:, h_idx, g_idx]
                y_p = Y_tr_p[:, h_idx, g_idx]
                sb = SeasonOnlyBaseline().fit(days_tr[ok], y_p[ok])
                sea_ind_phys_acc[:, h_idx, g_idx] += sb.predict(days_ind) / float(n_folds)

                pick = picks_f[(g_idx, h_idx)]
                pos_u = np.searchsorted(union_pk, pick)
                lo, hi = np.percentile(y_s[pick], (0.2, 99.8))
                y_fit = np.clip(y_s[pick], lo, hi)
                min_child = (200 if is_large_lgb else 300) if len(pick) >= 3000 else max(5, min(50, len(pick) // 10))
                mdl = lgb.LGBMRegressor(
                    n_estimators=lgbm_estimators,
                    learning_rate=(0.03 if is_large_lgb else 0.05),
                    num_leaves=(63 if is_large_lgb else 47),
                    min_child_samples=min_child,
                    subsample=(0.75 if is_large_lgb else 0.7),
                    subsample_freq=1,
                    colsample_bytree=0.5,
                    reg_lambda=(8.0 if is_large_lgb else 5.0),
                    n_jobs=(1 if os.name == "nt" else 4),
                    random_state=seed + 37 * f + 17 * g_idx + h_idx,
                    verbose=-1,
                )
                mdl.fit(X_tr_union[pos_u], y_fit)
                p_ind_lgb = mdl.predict(X_ind_lgbm).astype(np.float32)
                fold_lgb_ind_s[:, h_idx, g_idx] = p_ind_lgb
                lgb_ind_scal_acc[:, h_idx, g_idx] += p_ind_lgb / float(n_folds)
                if len(X_es) > 0:
                    pred_es_lgb_s[:, h_idx, g_idx] = mdl.predict(X_es).astype(np.float32)

                # Solar + Date LightGBM baseline
                mdl_sd = lgb.LGBMRegressor(
                    n_estimators=min(lgbm_estimators, 300),
                    learning_rate=0.05,
                    num_leaves=31,
                    min_child_samples=min_child,
                    subsample=0.7,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    reg_lambda=5.0,
                    n_jobs=(1 if os.name == "nt" else 4),
                    random_state=seed + 137 * f + 17 * g_idx + h_idx,
                    verbose=-1,
                )
                mdl_sd.fit(X_tr_sd_all[pick], y_fit)
                p_ind_sd = mdl_sd.predict(X_ind_sd).astype(np.float32)
                fold_sd_ind_s[:, h_idx, g_idx] = p_ind_sd
                sd_ind_scal_acc[:, h_idx, g_idx] += p_ind_sd / float(n_folds)
                if len(X_es_sd) > 0:
                    pred_es_sd_s[:, h_idx, g_idx] = mdl_sd.predict(X_es_sd).astype(np.float32)

        # Leak-free fold early_idx calibration for mix_early_cal
        f_cal_p, f_cal_s, _ = _fit_and_apply_early_cal_blend(
            early_wn_s={f: es_wn_s},
            early_lgb_s={f: pred_es_lgb_s},
            early_sd_s={f: pred_es_sd_s},
            early_y_s={f: Y_es_s},
            val_wn_s=fold_wn_ind_s,
            val_lgb_s=fold_lgb_ind_s,
            val_sd_s=fold_sd_ind_s,
            fold_slices=[(f, slice(0, n_ind_cells))],
        )
        cal_ind_phys_acc += f_cal_p / float(n_folds)
        cal_ind_scal_acc += f_cal_s / float(n_folds)

        del X_tr_union, X_tr_sd_all, X_es, X_es_sd, Y_tr_p, Y_tr_s, fold_lgb_ind_s, fold_sd_ind_s, f_cal_p, f_cal_s
        gc.collect()

        # Calibrate standardized Mix conformal quantiles strictly on dev `early_idx`
        if len(es_idx) > 0:
            _, es_mix_s = _mix_predictions(es_wn_s, pred_es_lgb_s, wn_weight=wn_weight_in_mix)
            sig_es = np.clip(es_sig_s, 0.05, 10.0)
            for g_idx in range(3):
                for h_idx in range(6):
                    ok_e = np.isfinite(Y_es_s[:, h_idx, g_idx]) & np.isfinite(es_mix_s[:, h_idx, g_idx])
                    if ok_e.sum() >= 10:
                        sc_e = np.abs(Y_es_s[ok_e, h_idx, g_idx] - es_mix_s[ok_e, h_idx, g_idx]) / sig_es[ok_e, h_idx, g_idx]
                        q80_folds[fi_pos, h_idx, g_idx] = _conformal_quantile(sc_e, alpha=0.20)
                        q95_folds[fi_pos, h_idx, g_idx] = _conformal_quantile(sc_e, alpha=0.05)
                    else:
                        q80_folds[fi_pos, h_idx, g_idx] = 1.28155
                        q95_folds[fi_pos, h_idx, g_idx] = 1.95996
        else:
            q80_folds[fi_pos] = 1.28155
            q95_folds[fi_pos] = 1.95996

    wn_s = wn_ind_scal_acc.astype(np.float32)
    lgb_s = lgb_ind_scal_acc.astype(np.float32)
    sd_s = sd_ind_scal_acc.astype(np.float32)
    wn_sig = np.clip(wn_ind_sig_acc.astype(np.float32), 0.05, 10.0)
    wn_p = from_scale(np.clip(wn_s, -12.0, 12.0)).astype(np.float32)
    lgb_p = from_scale(np.clip(lgb_s, -12.0, 12.0)).astype(np.float32)
    sd_p = from_scale(np.clip(sd_s, -12.0, 12.0)).astype(np.float32)
    mix_p, mix_s = _mix_predictions(wn_s, lgb_s, wn_weight=wn_weight_in_mix)
    cal_p = cal_ind_phys_acc.astype(np.float32)
    cal_s = cal_ind_scal_acc.astype(np.float32)
    sea_p = sea_ind_phys_acc.astype(np.float32)
    sea_s = to_scale(sea_p.astype(np.float64), lib=np).astype(np.float32)

    models_ind: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "season_only": (sea_p, sea_s),
        "solar_date_lgbm": (sd_p, sd_s),
        f"worldnet_{variant_name}": (wn_p, wn_s),
        "lightgbm_toscale_reg": (lgb_p, lgb_s),
        "model1_mix": (mix_p, mix_s),
        "mix_early_cal": (cal_p, cal_s),
    }

    # Subsets to score
    k_up = np.char.upper(kinds_ind.astype(str))
    subsets = {
        "all_locked_india": np.ones(n_ind_cells, dtype=bool),
        "tamil_nadu": k_up == "TN",
        "india_non_tn": k_up != "TN",
        "india_pre_2025": days_ind < 20250101,
        "india_2025_2026_forward": days_ind >= 20250101,
    }

    summary_rows: list[dict[str, Any]] = []
    per_lead_rows: list[dict[str, Any]] = []
    for sub_name, mk in subsets.items():
        if int(mk.sum()) < 20:
            continue
        t_sub = tiles_ind[mk]
        yp_sub, ys_sub = Y_ind_phys[mk], Y_ind_scal[mk]
        sp_sub, ss_sub = sea_p[mk], sea_s[mk]
        n_tiles_sub = int(len(np.unique(t_sub)))

        for mname, (mp_arr, ms_arr) in models_ind.items():
            mp_s, ms_s = mp_arr[mk], ms_arr[mk]
            for g_idx, g_name in enumerate(GASES):
                m6_p = _paired_mean6_with_boot(yp_sub[:, :, g_idx], mp_s[:, :, g_idx], sp_sub[:, :, g_idx], t_sub, n_boot, seed + g_idx)
                m6_s = _paired_mean6_with_boot(ys_sub[:, :, g_idx], ms_s[:, :, g_idx], ss_sub[:, :, g_idx], t_sub, n_boot, seed + 100 + g_idx)
                summary_rows.append(
                    {
                        "subset": sub_name,
                        "n_tiles": n_tiles_sub,
                        "n_cells": int(mk.sum()),
                        "model": mname,
                        "gas": g_name,
                        "mean6_R2_phys": round(m6_p["mean_r2"], 4),
                        "delta_vs_season_phys": round(m6_p["delta_mean_r2"], 4),
                        "ci_lo_phys": round(m6_p["delta_lo"], 4),
                        "ci_hi_phys": round(m6_p["delta_hi"], 4),
                        "mean6_R2_toscale": round(m6_s["mean_r2"], 4),
                        "delta_vs_season_toscale": round(m6_s["delta_mean_r2"], 4),
                        "ci_lo_toscale": round(m6_s["delta_lo"], 4),
                        "ci_hi_toscale": round(m6_s["delta_hi"], 4),
                    }
                )
                for h_idx, h_days in enumerate(HORIZONS_DAYS):
                    bp = paired_tile_block_bootstrap(yp_sub[:, h_idx, g_idx], mp_s[:, h_idx, g_idx], sp_sub[:, h_idx, g_idx], t_sub, n_boot=n_boot, seed=seed)
                    bs_ci = paired_tile_block_bootstrap(ys_sub[:, h_idx, g_idx], ms_s[:, h_idx, g_idx], ss_sub[:, h_idx, g_idx], t_sub, n_boot=n_boot, seed=seed)
                    per_lead_rows.append(
                        {
                            "subset": sub_name,
                            "model": mname,
                            "gas": g_name,
                            "lead_days": int(h_days),
                            "R2_phys": round(r2_score(yp_sub[:, h_idx, g_idx], mp_s[:, h_idx, g_idx]), 4),
                            "delta_vs_season_phys": round(bp["delta_r2"], 4),
                            "R2_toscale": round(r2_score(ys_sub[:, h_idx, g_idx], ms_s[:, h_idx, g_idx]), 4),
                            "delta_vs_season_toscale": round(bs_ci["delta_r2"], 4),
                        }
                    )

    # Conformal uncertainty coverage on All Locked India & Tamil Nadu
    q80 = q80_folds.mean(axis=0)[None, :, :]
    q95 = q95_folds.mean(axis=0)[None, :, :]
    z_map = {0.80: 1.28155, 0.95: 1.95996}
    cov_methods: dict[str, dict[float, tuple[np.ndarray, np.ndarray]]] = {
        "worldnet_logvar_uncal": {
            0.80: (wn_s - z_map[0.80] * wn_sig, wn_s + z_map[0.80] * wn_sig),
            0.95: (wn_s - z_map[0.95] * wn_sig, wn_s + z_map[0.95] * wn_sig),
        },
        "conformal_mix_dev_cal": {
            0.80: (mix_s - q80 * wn_sig, mix_s + q80 * wn_sig),
            0.95: (mix_s - q95 * wn_sig, mix_s + q95 * wn_sig),
        },
    }
    if run_split_cqr:
        dev_pool_idx = np.unique(
            np.concatenate([np.asarray(fi["val_idx"], dtype=np.int64) for fi in kfolds["folds"]])
        )
        valid_pool = ds_dev["C"][dev_pool_idx] > 0
        Y_dev_cqr = to_scale(
            np.moveaxis(ds_dev["Y"][dev_pool_idx], (1, 2), (-2, -1))[valid_pool].astype(np.float64), lib=np
        ).astype(np.float32)
        place_dev_cqr = np.broadcast_to(ds_dev["place"][dev_pool_idx][:, None, None], valid_pool.shape)[valid_pool]
        tiles_dev_cqr = np.broadcast_to(ds_dev["tile_ids"][dev_pool_idx][:, None, None], valid_pool.shape)[valid_pool]
        feat_names_cqr = worldnet_lgbm_feature_names()

        cqr_picks: dict[int, np.ndarray] = {}
        all_cqr_picks: list[np.ndarray] = []
        for g_idx in range(3):
            has_any = np.where(np.isfinite(Y_dev_cqr[:, :, g_idx]).any(axis=1))[0]
            if len(has_any) >= 40:
                pk = _even_place_rows(place_dev_cqr, has_any, max_cqr_rows, seed=seed + 300 + g_idx)
                cqr_picks[g_idx] = pk
                all_cqr_picks.append(pk)
        if all_cqr_picks:
            u_cqr_pk = np.unique(np.concatenate(all_cqr_picks))
            X_dev_cqr_union = _extract_lgbm_selected_rows(ds_dev, dev_pool_idx, picked_valid_idx=u_cqr_pk, chunk_scenes=256)
        else:
            u_cqr_pk = np.empty((0,), dtype=np.int64)
            X_dev_cqr_union = np.empty((0, len(feat_names_cqr)), dtype=np.float32)

        cqr_lo_80 = np.full_like(mix_s, np.nan)
        cqr_hi_80 = np.full_like(mix_s, np.nan)
        cqr_lo_95 = np.full_like(mix_s, np.nan)
        cqr_hi_95 = np.full_like(mix_s, np.nan)
        use_gpu_cqr = (not cpu_only) and torch.cuda.is_available()

        for g_idx, pick in cqr_picks.items():
            pos_u = np.searchsorted(u_cqr_pk, pick)
            cfg = QuantileTrainerConfig(
                hidden_dim=64,
                dropout=0.05,
                epochs=cqr_epochs,
                batch_size=min(2048, max(32, len(pick) // 4)),
                lr=3e-3,
                weight_decay=1e-2,
                use_amp=use_gpu_cqr,
                device_id=(0 if use_gpu_cqr else None),
                use_cosine_lr=True,
                early_stopping=True,
                eval_interval=5,
                patience=10,
                already_log_scaled=True,
                seed=seed + g_idx,
            )
            cal = SplitCQRCalibrator(cfg).fit(
                X_dev_cqr_union[pos_u],
                Y_dev_cqr[pick, :, g_idx],
                feature_names=feat_names_cqr,
                tile_ids_dev=tiles_dev_cqr[pick],
                cal_frac=0.25,
            )
            for h_idx in range(6):
                iv80 = cal.predict_interval(X_ind_lgbm, horizon_idx=h_idx, nominal_coverage=0.80)
                iv95 = cal.predict_interval(X_ind_lgbm, horizon_idx=h_idx, nominal_coverage=0.95)
                cqr_lo_80[:, h_idx, g_idx] = iv80.q_lo
                cqr_hi_80[:, h_idx, g_idx] = iv80.q_hi
                cqr_lo_95[:, h_idx, g_idx] = iv95.q_lo
                cqr_hi_95[:, h_idx, g_idx] = iv95.q_hi

        cov_methods["split_cqr_quantilenet"] = {
            0.80: (cqr_lo_80, cqr_hi_80),
            0.95: (cqr_lo_95, cqr_hi_95),
        }
        del X_dev_cqr_union, Y_dev_cqr
        gc.collect()
    coverage_rows: list[dict[str, Any]] = []
    for sub_name in ("all_locked_india", "tamil_nadu"):
        mk = subsets[sub_name]
        if int(mk.sum()) < 20:
            continue
        t_sub = tiles_ind[mk]
        ys_sub = Y_ind_scal[mk]
        yp_sub = Y_ind_phys[mk]
        for mname, d_cov in cov_methods.items():
            for nominal, tol in STAGE3_CQR_GATES.items():
                lo_s, hi_s = d_cov[nominal][0][mk], d_cov[nominal][1][mk]
                lo_p, hi_p = _unscale_bound_single(lo_s), _unscale_bound_single(hi_s)
                for g_idx, g_name in enumerate(GASES):
                    for h_idx, h_days in enumerate(HORIZONS_DAYS):
                        ev_s = evaluate_coverage_with_bootstrap(ys_sub[:, h_idx, g_idx], lo_s[:, h_idx, g_idx], hi_s[:, h_idx, g_idx], t_sub, nominal=nominal, tol=tol, n_boot=n_boot, seed=seed)
                        ev_p = evaluate_coverage_with_bootstrap(yp_sub[:, h_idx, g_idx], lo_p[:, h_idx, g_idx], hi_p[:, h_idx, g_idx], t_sub, nominal=nominal, tol=tol, n_boot=n_boot, seed=seed)
                        coverage_rows.append(
                            {
                                "subset": sub_name,
                                "method": mname,
                                "gas": g_name,
                                "lead_days": int(h_days),
                                "nominal": float(nominal),
                                "emp_coverage": round(float(ev_s["empirical_coverage"]), 4),
                                "cov_ci_lo": round(float(ev_s["coverage_ci_lo"]), 4),
                                "cov_ci_hi": round(float(ev_s["coverage_ci_hi"]), 4),
                                "within_gate": bool(ev_s["within_tolerance_gate"]),
                                "mean_width_phys": round(float(ev_p["mean_width"]), 4),
                            }
                        )

    # Shortcut & spectral probes over India & TN (Lead 0 & 30 d)
    probe_rows: list[dict[str, Any]] = []
    tot_ind_p = from_scale(np.clip(probe_ind_scal_acc["total"].astype(np.float32), -12.0, 12.0))
    for sub_name in ("all_locked_india", "tamil_nadu"):
        mk = subsets[sub_name]
        if int(mk.sum()) < 20:
            continue
        for pname in probe_names:
            p_p = from_scale(np.clip(probe_ind_scal_acc[pname].astype(np.float32), -12.0, 12.0))
            for h_idx in (0, 3):
                r_pr: dict[str, Any] = {"subset": sub_name, "probe": pname, "lead_days": int(HORIZONS_DAYS[h_idx])}
                for g_idx, g_name in enumerate(GASES):
                    rv = r2_score(Y_ind_phys[mk, h_idx, g_idx], p_p[mk, h_idx, g_idx])
                    rt = r2_score(Y_ind_phys[mk, h_idx, g_idx], tot_ind_p[mk, h_idx, g_idx])
                    r_pr[f"{g_name}_R2_phys"] = round(rv, 4)
                    r_pr[f"{g_name}_delta_vs_total"] = round(rv - rt, 4) if (np.isfinite(rv) and np.isfinite(rt)) else None
                probe_rows.append(r_pr)

    within_cross_ind = _compute_within_vs_cross_place_r2(
        Y_ind_scal,
        {f"worldnet_{variant_name}": wn_s, "lightgbm_toscale_reg": lgb_s, "model1_mix": mix_s},
        tiles_oof=tiles_ind,
    )
    missing_ind = audit_missing_labels_by_gas_and_lead(ds_india)

    india_export: dict[str, Any] = {}
    if out_dir is not None:
        from worldnet.stage3_eval import _write_full_oof_predictions

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(ds_india["tile_meta"]).to_csv(out_path / "india_tiles.csv", index=False)
        pd.DataFrame([meta_by_tile[t] for t in used_dev_tiles if t in meta_by_tile]).to_csv(out_path / "dev_tiles_used.csv", index=False)
        india_export = _write_full_oof_predictions(
            out_path=out_path,
            scale_name="locked_india",
            ds=ds_india,
            y_oof_phys=Y_ind_phys,
            oof_store={k: (v[0], v[1], {}) for k, v in models_ind.items()},
            oof_scene_idx=sc_ind.astype(np.int32),
            oof_cell_y=cy_ind.astype(np.uint8),
            oof_cell_x=cx_ind.astype(np.uint8),
            oof_fold=np.zeros(n_ind_cells, dtype=np.int8),
        )

    return {
        "mode": "final_one_shot_locked_india_evaluation",
        "frozen_variant": variant_name,
        "wn_weight_in_mix": float(wn_weight_in_mix),
        "n_dev_tiles": int(len(used_dev_tiles)),
        "n_india_tiles": int(len(ds_india["tile_meta"])),
        "n_tn_tiles": int(sum(1 for m in ds_india["tile_meta"] if m.get("kind") == "TN")),
        "min_dev_to_india_km": round(min_dev_to_ind_km, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "missing_labels_india": missing_ind,
        "india_export": india_export,
        "summary_table": summary_rows,
        "per_lead_table": per_lead_rows,
        "cqr_coverage_table": coverage_rows,
        "shortcut_probes": probe_rows,
        "within_vs_cross_india": within_cross_ind,
    }


def _paired_mean6_with_boot(
    y_true_6: np.ndarray,
    y_model_6: np.ndarray,
    y_ref_6: np.ndarray,
    tile_ids: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, float]:
    from worldnet.ablation_step2 import paired_tile_bootstrap_mean6
    return paired_tile_bootstrap_mean6(y_true_6, y_model_6, y_ref_6, tile_ids, n_boot=n_boot, seed=seed)
