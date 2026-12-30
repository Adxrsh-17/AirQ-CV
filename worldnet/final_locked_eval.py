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

import glob
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from calibration.cqr import (
    QuantileTrainerConfig,
    SplitCQRCalibrator,
    _conformal_quantile,
    evaluate_coverage_with_bootstrap,
)
from phase0.baselines import SeasonOnlyBaseline
from phase0.eval_protocol import paired_tile_block_bootstrap, r2_score
from worldnet.ablation_step2 import STEP2_VARIANTS, predict_fold_cells
from worldnet.architecture import GASES, HORIZONS_DAYS, from_scale, to_scale
from worldnet.cv import (
    _even_place_rows,
    _extract_lgbm_cell_matrix,
    audit_missing_labels_by_gas_and_lead,
    geodesic_distance_km,
    worldnet_lgbm_feature_names,
)
from worldnet.dataset import compute_train_stats
from worldnet.stage3_eval import (
    STAGE3_CQR_GATES,
    _compute_within_vs_cross_place_r2,
    _mix_predictions,
    _unscale_bound_single,
    build_stage3_variants,
)


def resolve_variant_spec(variant_name: str, coral_weight: float = 0.5) -> dict[str, Any]:
    all_v = {v["name"]: dict(v) for v in STEP2_VARIANTS + build_stage3_variants(coral_weight=coral_weight)}
    if variant_name not in all_v:
        raise ValueError(f"Unknown WorldNet variant '{variant_name}'. Choices: {sorted(all_v)}")
    return all_v[variant_name]


def _find_fold_checkpoints(variant_name: str, checkpoint_dirs: list[str] | None = None) -> dict[int, Path]:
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
            matches = sorted(glob.glob(os.path.join(root, "**", f"{variant_name}_fold{f}.pt"), recursive=True))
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
    ckpt_map = _find_fold_checkpoints(variant_name, checkpoint_dirs=checkpoint_dirs)
    if len(ckpt_map) != len(kfolds["folds"]):
        raise FileNotFoundError(
            f"Expected {len(kfolds['folds'])} checkpoints for '{variant_name}', found {sorted(ckpt_map)}."
        )

    # Distance audit between unique dev and unique India tiles
    d_lat = [float(m["lat"]) for m in ds_dev["tile_meta"]]
    d_lon = [float(m["lon"]) for m in ds_dev["tile_meta"]]
    i_lat = [float(m["lat"]) for m in ds_india["tile_meta"]]
    i_lon = [float(m["lon"]) for m in ds_india["tile_meta"]]
    d_mat = geodesic_distance_km(np.asarray(d_lat), np.asarray(d_lon), np.asarray(i_lat), np.asarray(i_lon))
    min_dev_to_ind_km = float(np.min(d_mat))

    # India ground truth arrays over all valid sub-cells (C > 0)
    ind_idx = np.arange(len(ds_india["X"]), dtype=np.int64)
    valid_ind = ds_india["C"] > 0
    X_ind_lgbm = np.moveaxis(_extract_lgbm_cell_matrix(ds_india, ind_idx), 1, -1)[valid_ind]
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
    sea_ind_phys_acc = np.zeros((n_ind_cells, 6, 3), dtype=np.float64)
    q80_folds = np.zeros((n_folds, 6, 3), dtype=np.float64)
    q95_folds = np.zeros((n_folds, 6, 3), dtype=np.float64)

    probe_names = ("total", "land_only", "no_past_images", "other_date", "blue_other_date", "other_place", "no_sun")
    probe_ind_scal_acc = {p: np.zeros((n_ind_cells, 6, 3), dtype=np.float64) for p in probe_names}

    for fi_pos, fi in enumerate(kfolds["folds"]):
        f = int(fi["fold"])
        tr_idx = np.asarray(fi["train_idx"], dtype=np.int64)
        es_idx = np.asarray(fi["early_idx"], dtype=np.int64)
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

        # WorldNet inference on strictly dev `early_idx` for leak-free Mix CQR calibration
        if len(es_idx) > 0:
            _, es_wn_s, es_sig_s = predict_fold_cells(
                ds=ds_dev, tr_idx=tr_idx, eval_idx=es_idx, state_dict=sd, variant=variant,
                device=dev_str, batch_size=24, probe="total", seed=seed + f, st_full=st_full,
            )
        else:
            es_wn_s = es_sig_s = np.empty((0, 6, 3), dtype=np.float32)

        # LightGBM & SeasonOnly fit strictly on dev `tr_idx`
        valid_tr = ds_dev["C"][tr_idx] > 0
        X_tr = np.moveaxis(_extract_lgbm_cell_matrix(ds_dev, tr_idx), 1, -1)[valid_tr]
        Y_tr_p = np.moveaxis(ds_dev["Y"][tr_idx], (1, 2), (-2, -1))[valid_tr]
        Y_tr_s = to_scale(Y_tr_p.astype(np.float64), lib=np)
        place_tr = np.broadcast_to(ds_dev["place"][tr_idx][:, None, None], valid_tr.shape)[valid_tr]
        days_tr = np.broadcast_to(ds_dev["days"][tr_idx][:, None, None], valid_tr.shape)[valid_tr]

        if len(es_idx) > 0:
            valid_es = ds_dev["C"][es_idx] > 0
            X_es = np.moveaxis(_extract_lgbm_cell_matrix(ds_dev, es_idx), 1, -1)[valid_es]
            Y_es_s = to_scale(np.moveaxis(ds_dev["Y"][es_idx], (1, 2), (-2, -1))[valid_es].astype(np.float64), lib=np)
            pred_es_lgb_s = np.full((len(X_es), 6, 3), np.nan, dtype=np.float32)
        else:
            X_es = np.empty((0, X_tr.shape[1]), dtype=np.float32)
            Y_es_s = pred_es_lgb_s = np.empty((0, 6, 3), dtype=np.float32)

        for g_idx in range(3):
            for h_idx in range(6):
                y_s = Y_tr_s[:, h_idx, g_idx]
                y_p = Y_tr_p[:, h_idx, g_idx]
                ok = np.where(np.isfinite(y_s) & np.isfinite(y_p))[0]
                if len(ok) < 20:
                    continue
                sb = SeasonOnlyBaseline().fit(days_tr[ok], y_p[ok])
                sea_ind_phys_acc[:, h_idx, g_idx] += sb.predict(days_ind) / float(n_folds)

                pick = _even_place_rows(place_tr, ok, max_lgbm_rows, seed=seed + 100 * f + 10 * g_idx + h_idx)
                lo, hi = np.percentile(y_s[pick], (0.2, 99.8))
                min_child = 300 if len(pick) >= 3000 else max(5, min(50, len(pick) // 10))
                mdl = lgb.LGBMRegressor(
                    n_estimators=lgbm_estimators,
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
                lgb_ind_scal_acc[:, h_idx, g_idx] += mdl.predict(X_ind_lgbm) / float(n_folds)
                if len(X_es) > 0:
                    pred_es_lgb_s[:, h_idx, g_idx] = mdl.predict(X_es).astype(np.float32)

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
    wn_sig = np.clip(wn_ind_sig_acc.astype(np.float32), 0.05, 10.0)
    wn_p = from_scale(np.clip(wn_s, -12.0, 12.0)).astype(np.float32)
    lgb_p = from_scale(np.clip(lgb_s, -12.0, 12.0)).astype(np.float32)
    mix_p, mix_s = _mix_predictions(wn_s, lgb_s, wn_weight=wn_weight_in_mix)
    sea_p = sea_ind_phys_acc.astype(np.float32)
    sea_s = to_scale(sea_p.astype(np.float64), lib=np).astype(np.float32)

    models_ind: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "season_only": (sea_p, sea_s),
        f"worldnet_{variant_name}": (wn_p, wn_s),
        "lightgbm_toscale_reg": (lgb_p, lgb_s),
        "model1_mix": (mix_p, mix_s),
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
        X_dev_cqr = np.moveaxis(_extract_lgbm_cell_matrix(ds_dev, dev_pool_idx), 1, -1)[valid_pool]
        Y_dev_cqr = to_scale(
            np.moveaxis(ds_dev["Y"][dev_pool_idx], (1, 2), (-2, -1))[valid_pool].astype(np.float64), lib=np
        ).astype(np.float32)
        place_dev_cqr = np.broadcast_to(ds_dev["place"][dev_pool_idx][:, None, None], valid_pool.shape)[valid_pool]
        tiles_dev_cqr = np.broadcast_to(ds_dev["tile_ids"][dev_pool_idx][:, None, None], valid_pool.shape)[valid_pool]
        feat_names_cqr = worldnet_lgbm_feature_names()

        cqr_lo_80 = np.full_like(mix_s, np.nan)
        cqr_hi_80 = np.full_like(mix_s, np.nan)
        cqr_lo_95 = np.full_like(mix_s, np.nan)
        cqr_hi_95 = np.full_like(mix_s, np.nan)
        use_gpu_cqr = (not cpu_only) and torch.cuda.is_available()

        for g_idx in range(3):
            has_any = np.where(np.isfinite(Y_dev_cqr[:, :, g_idx]).any(axis=1))[0]
            if len(has_any) < 40:
                continue
            pick = _even_place_rows(place_dev_cqr, has_any, max_cqr_rows, seed=seed + 300 + g_idx)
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
                X_dev_cqr[pick],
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

    return {
        "mode": "final_one_shot_locked_india_evaluation",
        "frozen_variant": variant_name,
        "wn_weight_in_mix": float(wn_weight_in_mix),
        "n_dev_tiles": int(len(ds_dev["tile_meta"])),
        "n_india_tiles": int(len(ds_india["tile_meta"])),
        "n_tn_tiles": int(sum(1 for m in ds_india["tile_meta"] if m.get("kind") == "TN")),
        "min_dev_to_india_km": round(min_dev_to_ind_km, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "missing_labels_india": missing_ind,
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
