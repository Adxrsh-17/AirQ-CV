#!/usr/bin/env python3
"""
AirQ-CV Unified Phase 0-6 GPU Training & Verification Runner (Kaggle T4 x2 / Cloud).

Cleanly separates:
  - Pure speed optimizations (default ON): decoupled pre-extracted caches (`subcells_5500m.npz` +
    `plume_tiles_343m.npz`, ZERO live COG downloads on GPU), `torch.amp.autocast("cuda", fp16)`
    + `GradScaler`, pinned RAM->VRAM transfers, `cudnn.benchmark`, and T4 x2 multi-GPU workers
    (`cuda:0`/`cuda:1`, `OMP_NUM_THREADS=1`).
  - Baseline scientific settings (preserved identically by default): `batch_size=64`, fixed LR
    (`use_cosine_lr=False`), `early_stopping=False`, LightGBM `(120, 10)`, full-I1 CQR split,
    strict locked India/TN + validation split enforcement (no fallbacks), controlled CORAL
    (`0.0 vs 0.5` with variance/count guard), and F3 WRI supervised training blocked (`F3=BLOCKED`).
  - Opt-in isolated method ablations (`--ablate-methods`): evaluates each PR #11 method change
    one-at-a-time (`early_stopping`, `lr_schedule`, `batch_size`, `lgbm_trees`, `cqr_i1_val_split`,
    and `plant_patch_cnn` [blocked]) with explicit per-change `before`/`after` metrics.
"""
from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

warnings.filterwarnings("ignore")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from calibration import (
    QuantileTrainerConfig,
    SplitCQRCalibrator,
    evaluate_coverage_with_bootstrap,
)
from domain_adapt import (
    CORALConfig,
    CORALDomainAdapter,
    negative_transfer_guard,
    per_region_bias_audit,
)
from phase0.baselines import (
    GASES,
    HORIZONS_DAYS,
    LightGBMBandsBaseline,
    SeasonOnlyBaseline,
)
from phase0.eval_protocol import evaluate_multi_horizon, r2_score
from phase0.learning_curve import run_baseline_learning_curve
from phase0.splits import (
    FIXED_LOCKED_TEST_COUNTRIES,
    FIXED_UNSEEN_TEST_COUNTRIES,
    FIXED_VAL_COUNTRIES,
    build_split_assignments,
    select_nested_curve_tiers,
    validate_strict_locked_splits,
)
from plumes import NO2_BLUE_SIGNATURE, evaluate_plume_controls, no_wind_reference_contrast
from scripts.extract_subcell_cache import build_cache_bundle
from shortcuts import (
    GroupDROConfig,
    GroupDROTrainer,
    SimplicityBiasProbe,
    assign_environment_groups,
    brightness_jitter_sensitivity,
    compute_shortcut_sample_weights,
    compute_surface_albedo_proxy,
    run_perturbation_suite,
)
from shortcuts.benchmark import FEATURE_NAMES_S2_AUX


CORAL_MIN_ROWS = 20
CORAL_MIN_VAR_RATIO = 0.05  # dimensionless: var(region) >= 5% of global training target variance
CORAL_MAX_DROP = 0.03


def inspect_kaggle_inputs(extra_dirs: tuple[str, ...] = ()) -> dict:
    search_roots = [d for d in ("/kaggle/input", *extra_dirs) if d and os.path.isdir(d)]
    info = {
        "search_roots": search_roots,
        "input_dirs": [],
        "subcell_caches": [],
        "plume_caches": [],
        "raw_tile_npz": 0,
    }
    for root in search_roots:
        info["input_dirs"].extend(sorted(os.listdir(root)))
        info["subcell_caches"].extend(sorted(glob.glob(os.path.join(root, "**", "subcells_5500m.npz"), recursive=True)))
        info["plume_caches"].extend(sorted(glob.glob(os.path.join(root, "**", "plume_tiles_343m.npz"), recursive=True)))
        info["raw_tile_npz"] += len(glob.glob(os.path.join(root, "**", "w_*.npz"), recursive=True))
    return info


def load_decoupled_cache(
    out_dir: str,
    extra_dirs: tuple[str, ...] = (),
    locked_dirs: tuple[str, ...] = (),
    curve_dates: int | None = None,
) -> dict | None:
    """
    Load pre-extracted sub-cell `.npz` caches without any live remote COG downloads.
    Supports merging a non-IND dev/val cache (`extra_dirs` / `/kaggle/input`) with a separately
    extracted locked India/TN evaluation cache (`locked_dirs`), and filtering nested
    `10 / 30 / 60`-date subsets via `curve_tier <= curve_dates` before training.
    """
    info = inspect_kaggle_inputs(extra_dirs=extra_dirs + locked_dirs)
    sub_npz_list = list(info["subcell_caches"])
    plume_npz = info["plume_caches"][0] if info["plume_caches"] else None

    if not sub_npz_list:
        raw_files: list[str] = []
        for root in info["search_roots"]:
            raw_files.extend(glob.glob(os.path.join(root, "**", "w_*.npz"), recursive=True))
        if len(raw_files) >= 4:
            local_raw = os.path.join(out_dir, "_linked_raw")
            local_cache = os.path.join(out_dir, "pilot_cache")
            os.makedirs(local_raw, exist_ok=True)
            for rf in raw_files:
                dst = os.path.join(local_raw, os.path.basename(rf))
                if not os.path.exists(dst):
                    os.symlink(rf, dst)
            build_cache_bundle(local_raw, local_cache, exclude_countries=(), min_valid_frac=0.50)
            p_sub = os.path.join(local_cache, "subcells_5500m.npz")
            if os.path.isfile(p_sub):
                sub_npz_list = [p_sub]
            p_plume = os.path.join(local_cache, "plume_tiles_343m.npz")
            if os.path.isfile(p_plume):
                plume_npz = p_plume

    if not sub_npz_list:
        return None

    loaded = [np.load(p, allow_pickle=False) for p in sub_npz_list]
    X = np.concatenate([z["X"].astype(np.float32) for z in loaded], axis=0)
    Y = np.concatenate([z["Y"].astype(np.float32) for z in loaded], axis=0)
    countries = np.concatenate([np.asarray([str(c) for c in z["countries"]], dtype=str) for z in loaded], axis=0)
    tile_ids = np.concatenate([np.asarray([str(t) for t in z["tile_ids"]], dtype=str) for z in loaded], axis=0)
    lat = np.concatenate([z["lat"].astype(np.float64) for z in loaded], axis=0)
    lon = np.concatenate([z["lon"].astype(np.float64) for z in loaded], axis=0)
    days = np.concatenate([z["days"].astype(np.int64) for z in loaded], axis=0)
    tiers = np.concatenate(
        [
            z["curve_tier"].astype(np.int16) if "curve_tier" in z else select_nested_curve_tiers(z["days"])
            for z in loaded
        ],
        axis=0,
    )
    fnames = [str(f) for f in loaded[0]["feature_names"]] if "feature_names" in loaded[0] else list(FEATURE_NAMES_S2_AUX)

    if curve_dates is not None:
        keep = tiers <= int(curve_dates)
        X, Y, countries, tile_ids = X[keep], Y[keep], countries[keep], tile_ids[keep]
        lat, lon, days, tiers = lat[keep], lon[keep], days[keep], tiers[keep]

    return {
        "X": X,
        "Y": Y,
        "feature_names": fnames,
        "countries": countries,
        "tile_ids": tile_ids,
        "lat": lat,
        "lon": lon,
        "days": days,
        "curve_tier": tiers,
        "plume_npz": plume_npz if (plume_npz and os.path.isfile(plume_npz)) else None,
        "inputs_info": info,
    }


def _train_single_gas_worker(payload: dict) -> tuple[str, dict]:
    """Train & evaluate one gas pinned to `cuda:device_id` using pure speedups & baseline method settings."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    g_name = payload["g_name"]
    dev_id = payload["device_id"]
    X = payload["X"]
    y_now = payload["Y_gas"]
    days = payload["days"]
    fnames = payload["fnames"]
    albedo = payload["albedo"]
    countries = payload["countries"]
    tile_ids = payload["tile_ids"]
    lat = payload["lat"]
    tr = payload["tr"]
    va = payload["va"]
    te_locked = payload["te_locked"]
    te_unseen = payload["te_unseen"]
    te_forward = payload["te_forward"]
    dev_only = bool(payload.get("dev_only", False))

    ok_tr = tr & np.isfinite(y_now)
    ok_va = va & np.isfinite(y_now)
    ok_te = (np.zeros_like(tr) if dev_only else te_locked) & np.isfinite(y_now)
    ok_unseen = (np.zeros_like(tr) if dev_only else te_unseen) & np.isfinite(y_now)
    ok_fwd = (np.zeros_like(tr) if dev_only else te_forward) & np.isfinite(y_now)
    min_eval_need = ok_va.sum() >= 4 if dev_only else ok_te.sum() >= 6
    if ok_tr.sum() < 12 or not min_eval_need:
        return g_name, {"status": "insufficient_samples", "n_tr": int(ok_tr.sum()), "n_va": int(ok_va.sum()), "n_te": int(ok_te.sum())}

    season_m = SeasonOnlyBaseline().fit(days[ok_tr], y_now[ok_tr])
    lgbm_m = LightGBMBandsBaseline(n_estimators=120, min_child_samples=10, random_state=0).fit(X[ok_tr], y_now[ok_tr], fnames)
    probe = SimplicityBiasProbe(alpha=5.0).fit(X[ok_tr], y_now[ok_tr], fnames)
    res_tr = probe.residuals(X[ok_tr], y_now[ok_tr])
    grp_ids, _ = assign_environment_groups(
        countries[ok_tr],
        albedo[ok_tr],
        lat=lat[ok_tr],
        albedo_bins=2,
        min_group_size=6,
        conflict_mask=(res_tr > float(np.quantile(res_tr, 0.80))),
    )
    sw = compute_shortcut_sample_weights(grp_ids, res_tr, group_power=0.75, conflict_boost=1.5)

    # Pure speedups only (use_amp=True, device_id=dev_id); baseline optimization kept intact
    nn_epochs = int(payload.get("nn_epochs", 100))
    erm_m = GroupDROTrainer(
        GroupDROConfig(
            mode="erm",
            epochs=nn_epochs,
            batch_size=64,
            dropout=0.0,
            weight_decay=1e-3,
            brightness_jitter_std=0.0,
            use_amp=True,
            use_cosine_lr=False,
            early_stopping=False,
            device_id=dev_id,
            seed=0,
        )
    ).fit(X[ok_tr], y_now[ok_tr], fnames, grp_ids)

    dro_m = GroupDROTrainer(
        GroupDROConfig(
            mode="group_dro",
            epochs=nn_epochs,
            batch_size=64,
            use_amp=True,
            use_cosine_lr=False,
            early_stopping=False,
            device_id=dev_id,
            seed=0,
        )
    ).fit(X[ok_tr], y_now[ok_tr], fnames, grp_ids, sample_weights=sw)

    def _eval_split(mask: np.ndarray, reg_label: str) -> list[dict]:
        if mask.sum() < 4:
            return []
        return evaluate_multi_horizon(
            {(g_name, 0): y_now[mask]},
            {
                "season_only": {(g_name, 0): season_m.predict(days[mask])},
                "lightgbm_bands": {(g_name, 0): lgbm_m.predict(X[mask])},
                "spectral_erm": {(g_name, 0): erm_m.predict(X[mask])},
                "spectral_group_dro": {(g_name, 0): dro_m.predict(X[mask])},
            },
            tile_ids=tile_ids[mask],
            region=reg_label,
            ref_model="season_only",
            n_boot=400,
            seed=0,
        ).to_dict(orient="records")

    val_metrics = _eval_split(ok_va, "dev_val")
    locked_ind_metrics = [] if dev_only else _eval_split(ok_te, "locked_IND")
    unseen_country_metrics = [] if dev_only else _eval_split(ok_unseen, "unseen_countries")
    forward_time_metrics = [] if dev_only else _eval_split(ok_fwd, "forward_time_2025")

    coral_report = {}
    ref_tr_var = float(np.var(y_now[ok_tr], ddof=1)) if ok_tr.sum() >= 2 else 0.0
    if ok_va.sum() >= 2:
        print(
            f"[CORAL:{g_name}] Thresholds: min_region_rows={CORAL_MIN_ROWS}, "
            f"min_var_ratio={CORAL_MIN_VAR_RATIO} (ref_train_var={ref_tr_var:.4e}), max_region_drop={CORAL_MAX_DROP}",
            flush=True,
        )
        coral_zero = CORALDomainAdapter(
            CORALConfig(
                epochs=min(80, nn_epochs),
                batch_size=64,
                lambda_coral=0.0,
                use_amp=True,
                use_cosine_lr=False,
                early_stopping=False,
                device_id=dev_id,
                seed=0,
            )
        ).fit(X[ok_tr], y_now[ok_tr], X[va], fnames)
        coral_on = CORALDomainAdapter(
            CORALConfig(
                epochs=min(80, nn_epochs),
                batch_size=64,
                lambda_coral=0.5,
                use_amp=True,
                use_cosine_lr=False,
                early_stopping=False,
                device_id=dev_id,
                seed=0,
            )
        ).fit(X[ok_tr], y_now[ok_tr], X[va], fnames)

        p_va_before = coral_zero.predict(X[ok_va])
        p_va_after = coral_on.predict(X[ok_va])
        audit_before = per_region_bias_audit(
            y_now[ok_va], p_va_before, countries[ok_va], min_region_rows=CORAL_MIN_ROWS, min_var_ratio=CORAL_MIN_VAR_RATIO, ref_target_var=ref_tr_var
        )
        audit_after = per_region_bias_audit(
            y_now[ok_va], p_va_after, countries[ok_va], min_region_rows=CORAL_MIN_ROWS, min_var_ratio=CORAL_MIN_VAR_RATIO, ref_target_var=ref_tr_var
        )
        guard = negative_transfer_guard(
            audit_before,
            audit_after,
            max_allowed_region_drop=CORAL_MAX_DROP,
            min_region_rows=CORAL_MIN_ROWS,
            min_var_ratio=CORAL_MIN_VAR_RATIO,
        )
        val_var = float(np.var(y_now[ok_va], ddof=1)) if ok_va.sum() >= 2 else 0.0
        coral_report = {
            "n_val": int(ok_va.sum()),
            "val_target_var": val_var,
            "ref_train_target_var": ref_tr_var,
            "val_var_ratio": float(val_var / ref_tr_var) if ref_tr_var > 1e-30 else 0.0,
            "val_r2_before_coral": r2_score(y_now[ok_va], p_va_before) if val_var > 1e-12 * max(ref_tr_var, 1e-30) else float("nan"),
            "val_r2_after_coral": r2_score(y_now[ok_va], p_va_after) if val_var > 1e-12 * max(ref_tr_var, 1e-30) else float("nan"),
            "val_guard": guard,
            "locked_ind_r2_before_coral": None if dev_only else r2_score(y_now[ok_te], coral_zero.predict(X[ok_te])),
            "locked_ind_r2_after_coral": None if dev_only else r2_score(y_now[ok_te], coral_on.predict(X[ok_te])),
        }

    eval_diag_m = ok_va if dev_only else ok_te
    pert = run_perturbation_suite(dro_m.predict, X[eval_diag_m], y_now[eval_diag_m], fnames, tile_ids[eval_diag_m], days[eval_diag_m])
    jit_before = brightness_jitter_sensitivity(erm_m.predict, X[eval_diag_m], fnames)
    jit_after = brightness_jitter_sensitivity(dro_m.predict, X[eval_diag_m], fnames)

    return g_name, {
        "device_used": f"cuda:{dev_id}" if torch.cuda.is_available() else "cpu",
        "mode": "dev_only" if dev_only else "full_eval",
        "val_metrics": val_metrics,
        "locked_ind_metrics": locked_ind_metrics,
        "unseen_country_metrics": unseen_country_metrics,
        "forward_time_metrics": forward_time_metrics,
        "final_test_results_blocked": dev_only,
        "brightness_jitter_before_rms": jit_before["max_rms_shift"],
        "brightness_jitter_after_rms": jit_after["max_rms_shift"],
        "perturbation_after_group_dro": pert.to_dict(orient="records"),
        "coral": coral_report,
    }


def run_isolated_method_ablations(
    X: np.ndarray,
    Y: np.ndarray,
    days: np.ndarray,
    tile_ids: np.ndarray,
    countries: np.ndarray,
    lat: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
    te: np.ndarray,
    fnames: list[str],
    epochs_nn: int = 100,
    seed: int = 0,
) -> dict:
    """
    Evaluate each PR #11 method change independently (`before` vs `after`) on identical splits:
      1. `early_stopping`: False vs True (val early stop every 5 epochs, patience 15)
      2. `lr_schedule`: use_cosine_lr=False vs True
      3. `batch_size`: 64 vs 512
      4. `lgbm_trees`: (120, 10) vs (160, 20)
      5. `cqr_i1_val_split`: full I1 vs 15% internal val carve-out
      6. `plant_patch_cnn`: BLOCKED_PENDING_GUIDE_APPROVAL (no supervised WRI labels)
    """
    y_no2 = Y[:, 0, 0]
    ok_tr = tr & np.isfinite(y_no2)
    ok_va = va & np.isfinite(y_no2)
    ok_te = te & np.isfinite(y_no2)

    albedo = compute_surface_albedo_proxy(X, fnames)
    probe = SimplicityBiasProbe(alpha=5.0).fit(X[ok_tr], y_no2[ok_tr], fnames)
    res_tr = probe.residuals(X[ok_tr], y_no2[ok_tr])
    grp_ids, _ = assign_environment_groups(
        countries[ok_tr],
        albedo[ok_tr],
        lat=lat[ok_tr],
        albedo_bins=2,
        min_group_size=6,
        conflict_mask=(res_tr > float(np.quantile(res_tr, 0.80))),
    )
    sw = compute_shortcut_sample_weights(grp_ids, res_tr, group_power=0.75, conflict_boost=1.5)

    def _fit_dro(**overrides) -> dict:
        kw = dict(mode="group_dro", epochs=epochs_nn, batch_size=64, use_amp=True, use_cosine_lr=False, early_stopping=False, seed=seed)
        kw.update(overrides)
        m = GroupDROTrainer(GroupDROConfig(**kw)).fit(
            X[ok_tr], y_no2[ok_tr], fnames, grp_ids, sample_weights=sw, X_val=X[ok_va], y_val=y_no2[ok_va]
        )
        return {
            "val_r2": r2_score(y_no2[ok_va], m.predict(X[ok_va])),
            "test_r2": r2_score(y_no2[ok_te], m.predict(X[ok_te])),
            "epochs_run": len(m.history_),
        }

    base_dro = _fit_dro()
    ab_early = _fit_dro(early_stopping=True, eval_interval=5, patience=15)
    ab_cosine = _fit_dro(use_cosine_lr=True)
    ab_bs512 = _fit_dro(batch_size=512)

    lgb_before = LightGBMBandsBaseline(n_estimators=120, min_child_samples=10, random_state=seed).fit(X[ok_tr], y_no2[ok_tr], fnames)
    lgb_after = LightGBMBandsBaseline(n_estimators=160, min_child_samples=20, random_state=seed).fit(X[ok_tr], y_no2[ok_tr], fnames)

    dev_m = tr | va
    Y_no2_mh = Y[:, :, 0]
    cal_b = SplitCQRCalibrator(QuantileTrainerConfig(epochs=epochs_nn, horizons=HORIZONS_DAYS, early_stopping=False, seed=seed))
    cal_b.fit(X[dev_m], Y_no2_mh[dev_m], fnames, tile_ids_dev=tile_ids[dev_m], cal_frac=0.30)
    cal_a = SplitCQRCalibrator(QuantileTrainerConfig(epochs=epochs_nn, horizons=HORIZONS_DAYS, early_stopping=True, eval_interval=5, patience=15, seed=seed))
    cal_a.fit(X[dev_m], Y_no2_mh[dev_m], fnames, tile_ids_dev=tile_ids[dev_m], cal_frac=0.30)

    iv80_b = cal_b.predict_interval(X[te], horizon_idx=0, nominal_coverage=0.80)
    iv80_a = cal_a.predict_interval(X[te], horizon_idx=0, nominal_coverage=0.80)

    return {
        "early_stopping": {"before": base_dro, "after": ab_early},
        "lr_schedule": {"before": base_dro, "after": ab_cosine},
        "batch_size": {"before": base_dro, "after": ab_bs512},
        "lgbm_trees": {
            "before": {"n_estimators": 120, "min_child_samples": 10, "val_r2": r2_score(y_no2[ok_va], lgb_before.predict(X[ok_va])), "test_r2": r2_score(y_no2[ok_te], lgb_before.predict(X[ok_te]))},
            "after": {"n_estimators": 160, "min_child_samples": 20, "val_r2": r2_score(y_no2[ok_va], lgb_after.predict(X[ok_va])), "test_r2": r2_score(y_no2[ok_te], lgb_after.predict(X[ok_te]))},
        },
        "cqr_i1_val_split": {
            "before": evaluate_coverage_with_bootstrap(Y_no2_mh[te, 0], iv80_b.q_lo, iv80_b.q_hi, tile_ids[te], nominal=0.80, tol=0.02),
            "after": evaluate_coverage_with_bootstrap(Y_no2_mh[te, 0], iv80_a.q_lo, iv80_a.q_hi, tile_ids[te], nominal=0.80, tol=0.02),
        },
        "plant_patch_cnn": {"status": "blocked_pending_guide_approval", "before": None, "after": None},
    }


def run_plumes_on_cache(plume_npz_path: str | None) -> dict:
    if not plume_npz_path or not os.path.isfile(plume_npz_path):
        return {"status": "skipped_no_plume_cache"}

    z = np.load(plume_npz_path, allow_pickle=False)
    tiles = sorted({k[:-3] for k in z.files if k.endswith("__X")})
    plant_tiles = [t for t in tiles if float(np.sum(z[f"{t}__P"])) >= 500.0 and z[f"{t}__X"].shape[0] >= 4]
    clean_tiles = [t for t in tiles if float(np.sum(z[f"{t}__P"])) < 10.0 and z[f"{t}__X"].shape[0] >= 4]
    if not plant_tiles:
        return {"status": "skipped_no_real_plant_tile"}

    pt_name = plant_tiles[0]
    pt_X = z[f"{pt_name}__X"]
    pt_P = z[f"{pt_name}__P"]
    # In 18-band WB18 schema: 12=T1(B01), 15=T2(B02), 16=T3(B03), 17=T4(B04)
    has_l1c_vis = pt_X.shape[1] >= 18
    vis_idxs = [12, 15, 16, 17] if has_l1c_vis else [12, 1, 2, 3]
    idxs = vis_idxs + [8, 10, 11]
    X_raw = np.maximum(pt_X[:, idxs].astype(np.float32) / 10000.0, 1e-4)
    contrast = no_wind_reference_contrast(np.log(X_raw), target_idx=0, surface_band_indices=(4, 5, 6), n_ref=3)
    Xp = contrast[:4].reshape(4, -1).T
    ok = np.isfinite(Xp).all(axis=1)
    Xp = Xp[ok]

    P_up = np.repeat(np.repeat(pt_P >= 500.0, 16, axis=0), 16, axis=1).ravel()[ok]
    if not P_up.any():
        h = contrast.shape[1]
        yy, xx = np.ogrid[:h, :h]
        P_up = (((yy - h // 2) ** 2 + (xx - h // 2) ** 2) <= 24 ** 2).ravel()[ok]

    X_nonplant = None
    if clean_tiles:
        ct_X = z[f"{clean_tiles[0]}__X"]
        cc = no_wind_reference_contrast(
            np.log(np.maximum(ct_X[:, idxs].astype(np.float32) / 10000.0, 1e-4)),
            target_idx=0,
            surface_band_indices=(4, 5, 6),
            n_ref=3,
        )
        Xc = cc[:4].reshape(4, -1).T
        okc = np.isfinite(Xc).all(axis=1)
        n_m = min(len(Xp), int(okc.sum()))
        if n_m >= 500:
            X_nonplant = Xc[okc][:n_m]

    metrics = evaluate_plume_controls(
        Xp,
        Xp[~P_up][: min(len(Xp), 6000)],
        P_up,
        X_nonplant_contrast=X_nonplant,
        signature_blue=NO2_BLUE_SIGNATURE,
        signature_placebo_swir=np.array([0.0, 0.0, -1.0, -1.0]),
        k=12,
        seed=0,
    )
    metrics["plant_tile"] = pt_name
    metrics["plume_band_level"] = "homogeneous_L1C_B01_B04" if has_l1c_vis else "mixed_L1C_T1_L2A_B2_B4"
    metrics["n_pixels"] = int(len(Xp))
    return metrics


def run_plants_on_real_tiles(raw_tiles_or_count: list[dict] | int) -> dict:
    """
    F3 (Power Plants) Gate:
    WRI power-plant masks (`P >= 500 MW`) are strictly evaluation-only under Section 4 rules.
    Supervised training of `PlantHead` / `PlantPatchCNN` on WRI labels is disabled and F3 is
    marked blocked pending explicit guide approval.
    """
    n_tiles = len(raw_tiles_or_count) if isinstance(raw_tiles_or_count, list) else int(raw_tiles_or_count)
    return {
        "status": "blocked_pending_guide_approval",
        "f3_gate": "BLOCKED",
        "reason": "WRI plant masks (P >= 500 MW) are evaluation-only; supervised training in PlantHead/PlantPatchCNN is prohibited without guide approval.",
        "wri_eval_tiles": n_tiles,
        "retired_unapproved_runs": {
            "gpu_run_ap_after": 0.015689,
            "v3_cpu_run_ap_after": 0.011618,
            "status": "INVALID_TRAINED_ON_UNAPPROVED_WRI_LABELS",
        },
        "meets_ap_gate_025": False,
    }


def run_cqr_worker(payload: dict) -> list[dict]:
    if payload.get("dev_only", False):
        return [{"status": "BLOCKED_IN_DEV_ONLY_MODE", "reason": "Final CQR test coverage requires held-out locked test split."}]
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    X, Y_no2, fnames = payload["X"], payload["Y_no2"], payload["fnames"]
    tile_ids, dev_m, te = payload["tile_ids"], payload["dev_m"], payload["te"]
    dev_id = payload["device_id"]

    cqr_results = []
    if dev_m.sum() >= 20 and te.sum() >= 6:
        cal = SplitCQRCalibrator(
            QuantileTrainerConfig(
                epochs=90,
                batch_size=64,
                horizons=HORIZONS_DAYS,
                use_amp=True,
                use_cosine_lr=False,
                early_stopping=False,
                device_id=dev_id,
                seed=0,
            )
        )
        cal.fit(X[dev_m], Y_no2[dev_m], fnames, tile_ids_dev=tile_ids[dev_m], cal_frac=0.30)
        for h_i, h_days in enumerate(HORIZONS_DAYS):
            if not np.isfinite(Y_no2[te, h_i]).any():
                continue
            iv80 = cal.predict_interval(X[te], horizon_idx=h_i, nominal_coverage=0.80)
            iv95 = cal.predict_interval(X[te], horizon_idx=h_i, nominal_coverage=0.95)
            c80 = evaluate_coverage_with_bootstrap(Y_no2[te, h_i], iv80.q_lo, iv80.q_hi, tile_ids[te], nominal=0.80, tol=0.02)
            c95 = evaluate_coverage_with_bootstrap(Y_no2[te, h_i], iv95.q_lo, iv95.q_hi, tile_ids[te], nominal=0.95, tol=0.01)
            cqr_results.append({"lead_days": h_days, "cov80": c80, "cov95": c95})
    return cqr_results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Decoupled Kaggle T4x2 GPU runner (pure speedups; strict locked splits).")
    ap.add_argument("--cache-dir", action="append", default=[])
    ap.add_argument("--locked-cache", action="append", default=[], help="Separate frozen IND/TN test cache directory.")
    ap.add_argument("--curve-dates", type=int, choices=[10, 30, 60], default=None, help="Filter nested learning-curve tier (10, 30, or 60 dates).")
    ap.add_argument("--ablate-methods", action="store_true", help="Run isolated per-method before/after ablations.")
    ap.add_argument(
        "--dev-only",
        action="store_true",
        help="Development-only mode: needs no IND data, strips held-out test countries, and blocks final test results.",
    )
    ap.add_argument("--nn-epochs", type=int, default=100, help="Training epochs for neural baselines/adapters.")
    ap.add_argument("--out-dir", default=None, help="Output directory override (defaults to /kaggle/working or runs/kaggle_eval).")
    ap.add_argument("--cpu-only", action="store_true", help="Force CPU execution without initializing CUDA.")
    args = ap.parse_args(argv)

    t0 = time.time()
    out_dir = args.out_dir or ("/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.join(REPO_ROOT, "runs", "kaggle_eval"))
    os.makedirs(out_dir, exist_ok=True)

    if args.dev_only and args.locked_cache:
        raise RuntimeError("--dev-only cannot be combined with --locked-cache (locked India must stay excluded).")

    use_cuda = (not args.cpu_only) and torch.cuda.is_available()
    n_gpus = torch.cuda.device_count() if use_cuda else 0
    print(f"[GPU] CUDA={use_cuda} count={n_gpus} dev_only={args.dev_only}", flush=True)
    for gi in range(n_gpus):
        print(f"[GPU] cuda:{gi} -> {torch.cuda.get_device_name(gi)}", flush=True)

    data = load_decoupled_cache(
        out_dir=out_dir,
        extra_dirs=tuple(args.cache_dir),
        locked_dirs=() if args.dev_only else tuple(args.locked_cache),
        curve_dates=args.curve_dates,
    )
    if data is None:
        print("[ERROR] No pre-extracted cache found (`subcells_5500m.npz` or `w_*.npz`); live COG downloads are disabled on GPU.", flush=True)
        return 1

    if args.dev_only:
        held_out = set(FIXED_LOCKED_TEST_COUNTRIES) | set(FIXED_UNSEEN_TEST_COUNTRIES)
        dev_keep = ~np.isin(np.asarray(data["countries"], dtype=str), sorted(held_out))
        for arr_k in ("X", "Y", "countries", "tile_ids", "lat", "lon", "days", "curve_tier"):
            data[arr_k] = data[arr_k][dev_keep]

    # Strict Phase 0 splits: fixed pre-registered val, unseen-country, forward-time & locked IND/TN
    splits = build_split_assignments(
        countries=data["countries"],
        lat=data["lat"],
        lon=data["lon"],
        days=data["days"],
        n_folds=4,
        val_fold=1,
        locked_countries=FIXED_LOCKED_TEST_COUNTRIES,
        fixed_val_countries=FIXED_VAL_COUNTRIES,
        fixed_unseen_test_countries=FIXED_UNSEEN_TEST_COUNTRIES,
        test_fold=0,
        buffer_km=250.0,
    )
    validate_strict_locked_splits(
        splits,
        data["countries"],
        lat=data["lat"],
        lon=data["lon"],
        require_india=(not args.dev_only),
        require_tamil_nadu=(not args.dev_only),
        min_locked_test=(0 if args.dev_only else 1),
        min_unseen_country_test=(0 if args.dev_only else 1),
        min_forward_test=(0 if args.dev_only else 1),
        min_val=4,
        min_train=12,
    )
    tr, va = splits["train"], splits["val"]
    te = np.zeros_like(tr) if args.dev_only else splits["locked_test"]
    te_unseen = np.zeros_like(tr) if args.dev_only else splits["unseen_country_test"]
    te_forward = np.zeros_like(tr) if args.dev_only else splits["forward_test"]

    X, Y, days = data["X"], data["Y"], data["days"]
    fnames = data["feature_names"]
    albedo = compute_surface_albedo_proxy(X, fnames)

    gas_jobs = [
        {
            "g_name": g_name,
            "device_id": (g_idx % max(n_gpus, 1)),
            "X": X,
            "Y_gas": Y[:, 0, g_idx],
            "days": days,
            "fnames": fnames,
            "albedo": albedo,
            "countries": data["countries"],
            "tile_ids": data["tile_ids"],
            "lat": data["lat"],
            "tr": tr,
            "va": va,
            "te_locked": te,
            "te_unseen": te_unseen,
            "te_forward": te_forward,
            "dev_only": args.dev_only,
            "nn_epochs": args.nn_epochs,
        }
        for g_idx, g_name in enumerate(GASES)
    ]

    gas_summaries: dict[str, dict] = {}
    if n_gpus >= 2:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(2, n_gpus), mp_context=ctx) as ex:
            for fut in as_completed([ex.submit(_train_single_gas_worker, job) for job in gas_jobs]):
                gn, res = fut.result()
                gas_summaries[gn] = res
    else:
        for job in gas_jobs:
            gn, res = _train_single_gas_worker(job)
            gas_summaries[gn] = res

    cqr_results = run_cqr_worker(
        {
            "X": X,
            "Y_no2": Y[:, :, 0],
            "fnames": fnames,
            "tile_ids": data["tile_ids"],
            "dev_m": (tr | va),
            "te": te,
            "device_id": 1 if n_gpus >= 2 else 0,
            "dev_only": args.dev_only,
            "nn_epochs": args.nn_epochs,
        }
    )
    plume_res = {"status": "BLOCKED_IN_DEV_ONLY_MODE"} if args.dev_only else run_plumes_on_cache(data["plume_npz"])
    plant_res = run_plants_on_real_tiles(len(set(data["tile_ids"])))
    learning_curve_dev = (
        run_baseline_learning_curve(
            X=X,
            Y=Y,
            days=days,
            curve_tier=data["curve_tier"],
            tile_ids=data["tile_ids"],
            countries=data["countries"],
            lat=data["lat"],
            lon=data["lon"],
            train_mask=tr,
            eval_mask=va,
            feature_names=fnames,
            eval_split_name="val",
            n_boot=300,
            seed=0,
        )
        if args.dev_only
        else {"status": "run_with_--dev-only_for_val_curve"}
    )

    method_ablations = (
        run_isolated_method_ablations(
            X, Y, days, data["tile_ids"], data["countries"], data["lat"], tr, va, (va if args.dev_only else te), fnames
        )
        if args.ablate_methods
        else {"status": "not_run_pass_--ablate-methods"}
    )

    summary = {
        "mode": "dev_only" if args.dev_only else "full_eval",
        "final_test_results": "BLOCKED_IN_DEV_ONLY_MODE" if args.dev_only else "ENABLED",
        "runtime_sec": round(time.time() - t0, 1),
        "cuda_devices": ([torch.cuda.get_device_name(i) for i in range(n_gpus)] if use_cuda else []) or ["cpu"],
        "kaggle_inputs": data["inputs_info"],
        "n_subcells_5500m": int(len(X)),
        "n_tiles": int(len(set(data["tile_ids"]))),
        "split_counts": {k: (0 if args.dev_only and k in ("locked_test", "unseen_country_test", "forward_test") else int(v.sum())) for k, v in splits.items() if k != "folds"},
        "gas_summaries": gas_summaries,
        "dev_learning_curve": learning_curve_dev,
        "plumes_cmfsat": plume_res,
        "plants_flicker": plant_res,
        "cqr_no2_horizons": cqr_results,
        "isolated_method_ablations": method_ablations,
    }

    out_name = "airq_dev_only_results.json" if args.dev_only else "airq_kaggle_results.json"
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    print(json.dumps(summary, indent=2, default=str)[:4000], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
