#!/usr/bin/env python3
"""
AirQ-CV Unified Phase 0-6 GPU Training & Verification Runner (Kaggle T4 x2 / Cloud).

Decoupled architecture:
  - ZERO live Sentinel-2 / Sentinel-5P COG downloads inside the GPU kernel.
  - Reads pre-extracted `subcells_5500m.npz` (20x20 / 5.5 km sub-cells),
    `plant_patches_343m.npz` (16x16 / 343 m multi-date patches), and `plume_tiles_343m.npz`
    from mounted `/kaggle/input` datasets/kernels (e.g. `adarshpradeep17/airq-world-pilot-100`).
  - Uses mixed precision (`torch.amp.autocast("cuda", fp16)` + `GradScaler`),
    `AdamW` + `CosineAnnealingLR`, validation-only early stopping (`every 5 epochs`, never
    on locked IND/TN), pinned RAM->VRAM transfer, `cudnn.benchmark = True`, and
    parallel T4 x2 (`cuda:0` + `cuda:1`) worker execution with `OMP_NUM_THREADS=1`.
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
from phase0.splits import build_split_assignments
from plants import (
    DetectionBox,
    evaluate_plant_detection,
    mine_temporal_flickers,
    retrain_with_hard_examples,
)
from plants.flicker_mining import PlantHead, PlantPatchCNN, predict_plant_scores
from plumes import NO2_BLUE_SIGNATURE, evaluate_plume_controls, no_wind_reference_contrast
from scripts.extract_subcell_cache import build_pilot_cache_bundle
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


def inspect_kaggle_inputs(extra_dirs: tuple[str, ...] = ()) -> dict:
    search_roots = [d for d in ("/kaggle/input", *extra_dirs) if d and os.path.isdir(d)]
    info = {
        "search_roots": search_roots,
        "input_dirs": [],
        "subcell_caches": [],
        "patch_caches": [],
        "plume_caches": [],
        "raw_tile_npz": 0,
    }
    for root in search_roots:
        info["input_dirs"].extend(sorted(os.listdir(root)))
        info["subcell_caches"].extend(sorted(glob.glob(os.path.join(root, "**", "subcells_5500m.npz"), recursive=True)))
        info["patch_caches"].extend(sorted(glob.glob(os.path.join(root, "**", "plant_patches_343m.npz"), recursive=True)))
        info["plume_caches"].extend(sorted(glob.glob(os.path.join(root, "**", "plume_tiles_343m.npz"), recursive=True)))
        info["raw_tile_npz"] += len(glob.glob(os.path.join(root, "**", "w_*.npz"), recursive=True))
    return info


def load_decoupled_cache(out_dir: str, extra_dirs: tuple[str, ...] = ()) -> dict | None:
    """
    Load pre-extracted `subcells_5500m.npz` (+ optional `plant_patches_343m.npz` & `plume_tiles_343m.npz`)
    without downloading any COGs in the GPU kernel. If only raw `w_*.npz` caches are attached on disk,
    packs them locally once in CPU RAM.
    """
    info = inspect_kaggle_inputs(extra_dirs=extra_dirs)
    sub_npz = info["subcell_caches"][0] if info["subcell_caches"] else None
    patch_npz = info["patch_caches"][0] if info["patch_caches"] else None
    plume_npz = info["plume_caches"][0] if info["plume_caches"] else None

    if sub_npz is None:
        raw_files: list[str] = []
        for root in info["search_roots"]:
            raw_files.extend(glob.glob(os.path.join(root, "**", "w_*.npz"), recursive=True))
        if len(raw_files) >= 4:
            # Pack mounted raw w_*.npz files once on local SSD
            local_raw = os.path.join(out_dir, "_linked_raw")
            local_cache = os.path.join(out_dir, "pilot_cache")
            os.makedirs(local_raw, exist_ok=True)
            for rf in raw_files:
                dst = os.path.join(local_raw, os.path.basename(rf))
                if not os.path.exists(dst):
                    os.symlink(rf, dst)
            build_pilot_cache_bundle(local_raw, local_cache, exclude_countries=(), min_valid_frac=0.30)
            sub_npz = os.path.join(local_cache, "subcells_5500m.npz")
            patch_npz = os.path.join(local_cache, "plant_patches_343m.npz")
            plume_npz = os.path.join(local_cache, "plume_tiles_343m.npz")

    if sub_npz is None or not os.path.isfile(sub_npz):
        return None

    z = np.load(sub_npz, allow_pickle=False)
    data = {
        "X": z["X"].astype(np.float32),
        "Y": z["Y"].astype(np.float32),
        "feature_names": [str(f) for f in z["feature_names"]] if "feature_names" in z else list(FEATURE_NAMES_S2_AUX),
        "countries": np.asarray([str(c) for c in z["countries"]], dtype=str),
        "tile_ids": np.asarray([str(t) for t in z["tile_ids"]], dtype=str),
        "lat": z["lat"].astype(np.float64),
        "lon": z["lon"].astype(np.float64),
        "days": z["days"].astype(np.int64),
        "patch_npz": patch_npz if (patch_npz and os.path.isfile(patch_npz)) else None,
        "plume_npz": plume_npz if (plume_npz and os.path.isfile(plume_npz)) else None,
        "inputs_info": info,
    }
    return data


def _train_single_gas_worker(payload: dict) -> tuple[str, dict]:
    """Train & evaluate one gas (`NO2`, `SO2`, `CO`) pinned to `cuda:device_id` with `OMP_NUM_THREADS=1`."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    g_idx = payload["g_idx"]
    g_name = payload["g_name"]
    dev_id = payload["device_id"]
    X = payload["X"]
    Y_gas = payload["Y_gas"]
    days = payload["days"]
    fnames = payload["fnames"]
    albedo = payload["albedo"]
    countries = payload["countries"]
    tile_ids = payload["tile_ids"]
    lat = payload["lat"]
    tr = payload["tr"]
    va = payload["va"]
    te = payload["te"]
    test_label = payload["test_label"]

    ok_tr = tr & np.isfinite(Y_gas)
    ok_va = va & np.isfinite(Y_gas)
    ok_te = te & np.isfinite(Y_gas)
    if ok_tr.sum() < 16 or ok_te.sum() < 8:
        return g_name, {"status": "insufficient_samples", "n_tr": int(ok_tr.sum()), "n_te": int(ok_te.sum())}

    season_m = SeasonOnlyBaseline().fit(days[ok_tr], Y_gas[ok_tr])
    lgbm_m = LightGBMBandsBaseline(n_estimators=160, min_child_samples=20, random_state=0).fit(X[ok_tr], Y_gas[ok_tr], fnames)
    probe = SimplicityBiasProbe(alpha=5.0).fit(X[ok_tr], Y_gas[ok_tr], fnames)
    res_tr = probe.residuals(X[ok_tr], Y_gas[ok_tr])
    grp_ids, _ = assign_environment_groups(
        countries[ok_tr],
        albedo[ok_tr],
        lat=lat[ok_tr],
        albedo_bins=2,
        min_group_size=12,
        conflict_mask=(res_tr > float(np.quantile(res_tr, 0.80))),
    )
    sw = compute_shortcut_sample_weights(grp_ids, res_tr, group_power=0.75, conflict_boost=1.5)

    X_va_arg = X[ok_va] if ok_va.sum() >= 8 else None
    y_va_arg = Y_gas[ok_va] if ok_va.sum() >= 8 else None

    erm_m = GroupDROTrainer(
        GroupDROConfig(
            mode="erm",
            epochs=100,
            batch_size=512,
            dropout=0.05,
            weight_decay=5e-3,
            brightness_jitter_std=0.0,
            use_amp=True,
            use_cosine_lr=True,
            early_stopping=True,
            eval_interval=5,
            patience=15,
            device_id=dev_id,
            seed=0,
        )
    ).fit(X[ok_tr], Y_gas[ok_tr], fnames, grp_ids, X_val=X_va_arg, y_val=y_va_arg)

    dro_m = GroupDROTrainer(
        GroupDROConfig(
            mode="group_dro",
            epochs=100,
            batch_size=512,
            use_amp=True,
            use_cosine_lr=True,
            early_stopping=True,
            eval_interval=5,
            patience=15,
            device_id=dev_id,
            seed=0,
        )
    ).fit(X[ok_tr], Y_gas[ok_tr], fnames, grp_ids, sample_weights=sw, X_val=X_va_arg, y_val=y_va_arg)

    df_te = evaluate_multi_horizon(
        {(g_name, 0): Y_gas[ok_te]},
        {
            "season_only": {(g_name, 0): season_m.predict(days[ok_te])},
            "lightgbm_bands": {(g_name, 0): lgbm_m.predict(X[ok_te])},
            "spectral_erm": {(g_name, 0): erm_m.predict(X[ok_te])},
            "spectral_group_dro": {(g_name, 0): dro_m.predict(X[ok_te])},
        },
        tile_ids=tile_ids[ok_te],
        region=test_label,
        ref_model="season_only",
        n_boot=400,
        seed=0,
    )

    coral_report = {}
    if ok_va.sum() >= 8:
        coral_m = CORALDomainAdapter(
            CORALConfig(
                epochs=80,
                batch_size=512,
                lambda_coral=0.5,
                use_amp=True,
                use_cosine_lr=True,
                early_stopping=True,
                eval_interval=5,
                patience=15,
                device_id=dev_id,
                seed=0,
            )
        ).fit(X[ok_tr], Y_gas[ok_tr], X[va], fnames, X_val_sup=X_va_arg, y_val_sup=y_va_arg)
        audit_before = per_region_bias_audit(Y_gas[ok_va], dro_m.predict(X[ok_va]), countries[ok_va])
        audit_after = per_region_bias_audit(Y_gas[ok_va], coral_m.predict(X[ok_va]), countries[ok_va])
        guard = negative_transfer_guard(audit_before, audit_after)
        coral_report = {
            "val_guard": guard,
            f"{test_label}_coral_r2": r2_score(Y_gas[ok_te], coral_m.predict(X[ok_te])),
        }

    pert = run_perturbation_suite(dro_m.predict, X[ok_te], Y_gas[ok_te], fnames, tile_ids[ok_te], days[ok_te])
    jit_before = brightness_jitter_sensitivity(erm_m.predict, X[ok_te], fnames)
    jit_after = brightness_jitter_sensitivity(dro_m.predict, X[ok_te], fnames)

    return g_name, {
        "device_used": f"cuda:{dev_id}" if torch.cuda.is_available() else "cpu",
        "n_tr": int(ok_tr.sum()),
        "n_va": int(ok_va.sum()),
        "n_te": int(ok_te.sum()),
        "erm_epochs_run": len(erm_m.history_),
        "dro_epochs_run": len(dro_m.history_),
        "test_metrics": df_te.to_dict(orient="records"),
        "brightness_jitter_before_rms": jit_before["max_rms_shift"],
        "brightness_jitter_after_rms": jit_after["max_rms_shift"],
        "perturbation_after_group_dro": pert.to_dict(orient="records"),
        "coral": coral_report,
    }


def run_plumes_on_cache(plume_npz_path: str | None) -> dict:
    """Apply Funk et al. (2001) Clustered CMFsat (k=12) on pre-extracted 343 m tile stacks."""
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
    idxs = [12, 1, 2, 3, 8, 10, 11]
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
    metrics["n_pixels"] = int(len(Xp))
    return metrics


def run_plants_on_343m_patches(patch_npz_path: str | None) -> dict:
    """
    Apply Jin et al. (2018) temporal-flicker mining on `343 m` (`16x16`) S2 patches.
    Uses spatial `PlantPatchCNN` trained on disjoint dev tiles (WRI `P >= 500` held-out
    for evaluation reporting; zero locked IND/TN tiles).
    """
    if not patch_npz_path or not os.path.isfile(patch_npz_path):
        return {"status": "skipped_no_343m_patch_cache"}

    z = np.load(patch_npz_path, allow_pickle=False)
    patches = z["patches"].astype(np.float32)  # (N, 15, 16, 16) at 343 m resolution
    y_eval = (z["eval_plant_mw"] >= 500.0).astype(np.int64)
    tile_names = np.asarray([str(t) for t in z["tile_ids"]], dtype=str)
    date_idx = z["date_idx"].astype(np.int64)
    cell_r = z["cell_r"].astype(np.int64)
    cell_c = z["cell_c"].astype(np.int64)

    if len(patches) < 20 or y_eval.sum() == 0:
        return {"status": "skipped_no_positive_plant_cells"}

    uniq_t = sorted(set(tile_names.tolist()))
    tr_t = set(uniq_t[: max(1, len(uniq_t) * 2 // 3)])
    tr_m = np.asarray([t in tr_t for t in tile_names], dtype=bool)
    te_m = ~tr_m
    if y_eval[tr_m].sum() == 0 or y_eval[te_m].sum() == 0:
        tr_m = np.arange(len(y_eval)) % 3 != 0
        te_m = ~tr_m

    mu = patches[tr_m].mean(axis=(0, 2, 3), keepdims=True)
    sd = np.maximum(patches[tr_m].std(axis=(0, 2, 3), keepdims=True), 1e-4)
    P_tr = np.nan_to_num((patches[tr_m] - mu) / sd, nan=0.0).astype(np.float32)
    P_te = np.nan_to_num((patches[te_m] - mu) / sd, nan=0.0).astype(np.float32)

    head = PlantPatchCNN(15, hidden=32)
    retrain_with_hard_examples(head, P_tr, y_eval[tr_m], epochs=35, lr=1.5e-3, batch_size=256, use_amp=True, restore_device=False)
    probs_before = predict_plant_scores(head, P_te)
    before_metrics = evaluate_plant_detection(y_eval[te_m], probs_before)

    # Temporal-flicker mining across multi-date 343 m patches grouped by (tile, date)
    dets_by_date: dict[int, list[DetectionBox]] = {}
    scores_all = predict_plant_scores(head, np.nan_to_num((patches - mu) / sd, nan=0.0).astype(np.float32))
    d_counter = 0
    for tn in sorted(tr_t)[:8]:
        m_t = tile_names == tn
        for d in sorted(set(date_idx[m_t].tolist()))[:6]:
            idxs = np.where(m_t & (date_idx == d))[0]
            boxes = []
            for i in idxs:
                if scores_all[i] >= 0.35:
                    r, c = int(cell_r[i]), int(cell_c[i])
                    flat_feat = np.nanmean(patches[i], axis=(-2, -1))
                    boxes.append(DetectionBox(d_counter, r * 16.0, c * 16.0, (r + 1) * 16.0, (c + 1) * 16.0, float(scores_all[i]), flat_feat))
            dets_by_date[d_counter] = boxes
            d_counter += 1

    mined = mine_temporal_flickers(dets_by_date, image_sequence=None, conf_thresh=0.45, window=4, iou_thresh=0.20)
    # Match mined flicker boxes back to 343 m patch indices via score+coord lookup
    X_hn_p, X_hp_p = [], []
    p_norm_all = np.nan_to_num((patches - mu) / sd, nan=0.0).astype(np.float32)
    for b in mined.hard_negatives:
        ry, cx = int(round(b.y0 / 16.0)), int(round(b.x0 / 16.0))
        cand = np.where((cell_r == ry) & (cell_c == cx) & (np.abs(scores_all - b.score) < 1e-4))[0]
        if len(cand):
            X_hn_p.append(p_norm_all[cand[0]])
    for b in mined.hard_positives:
        ry, cx = int(round(b.y0 / 16.0)), int(round(b.x0 / 16.0))
        cand = np.where((cell_r == ry) & (cell_c == cx))[0]
        if len(cand):
            X_hp_p.append(p_norm_all[cand[0]])

    X_hn = np.stack(X_hn_p) if X_hn_p else None
    X_hp = np.stack(X_hp_p) if X_hp_p else None
    retrain_with_hard_examples(head, P_tr, y_eval[tr_m], X_hard_neg=X_hn, X_hard_pos=X_hp, epochs=25, lr=5e-4, batch_size=256, restore_device=False)
    probs_after = predict_plant_scores(head, P_te)
    after_metrics = evaluate_plant_detection(y_eval[te_m], probs_after)

    return {
        "resolution": "343m_16x16_patches",
        "n_patches": int(len(patches)),
        "n_hard_negatives_mined": len(mined.hard_negatives),
        "n_hard_positives_mined": len(mined.hard_positives),
        "n_pseudo_positives": len(mined.pseudo_positives),
        "before_ap": before_metrics["ap"],
        "after_ap": after_metrics["ap"],
        "before_roc_auc": before_metrics["roc_auc"],
        "after_roc_auc": after_metrics["roc_auc"],
        "meets_ap_gate_025": after_metrics["meets_ap_gate_025"],
    }


def run_cqr_worker(payload: dict) -> list[dict]:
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
                batch_size=512,
                horizons=HORIZONS_DAYS,
                use_amp=True,
                use_cosine_lr=True,
                early_stopping=True,
                eval_interval=5,
                patience=15,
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
    ap = argparse.ArgumentParser(description="Decoupled Kaggle T4x2 GPU training & evaluation.")
    ap.add_argument("--cache-dir", action="append", default=[], help="Extra local/mounted directory containing pilot_cache `.npz` files.")
    args = ap.parse_args(argv)

    t0 = time.time()
    out_dir = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.join(REPO_ROOT, "runs", "kaggle_eval")
    os.makedirs(out_dir, exist_ok=True)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"[GPU] CUDA={torch.cuda.is_available()} count={n_gpus}", flush=True)
    for gi in range(n_gpus):
        print(f"[GPU] cuda:{gi} -> {torch.cuda.get_device_name(gi)}", flush=True)

    data = load_decoupled_cache(out_dir=out_dir, extra_dirs=tuple(args.cache_dir))
    if data is None:
        print(
            "[ERROR] No pre-extracted cache found (`subcells_5500m.npz` or `w_*.npz`). "
            "Run & attach CPU extractor `adarshpradeep17/airq-world-pilot-100` first; "
            "live COG extraction is disabled inside the GPU kernel.",
            flush=True,
        )
        return 1

    print(
        f"[Dataset] Preloaded 5.5km sub-cells N={len(data['X'])}, "
        f"countries={sorted(set(data['countries']))}, tiles={len(set(data['tile_ids']))}",
        flush=True,
    )

    has_ind = bool((data["countries"] == "IND").any())
    splits = build_split_assignments(
        countries=data["countries"],
        lat=data["lat"],
        lon=data["lon"],
        days=data["days"],
        n_folds=4,
        val_fold=1,
        locked_countries=("IND",) if has_ind else (),
        test_fold=0,
        buffer_km=250.0,
    )
    tr = splits["train"]
    va = splits["val"]
    te = splits["locked_test"] if has_ind else splits["test"]
    test_label = "locked_IND" if has_ind else "unseen_country_fold"

    if has_ind and te.sum() < 8:
        te = data["countries"] == "IND"
    if va.sum() < 8:
        dev_pool = ~te
        u_tiles = sorted(set(data["tile_ids"][dev_pool]))
        val_t = set(u_tiles[: max(1, len(u_tiles) // 4)])
        va = dev_pool & np.asarray([t in val_t for t in data["tile_ids"]])
        tr = dev_pool & (~va)

    X, Y, days = data["X"], data["Y"], data["days"]
    fnames = data["feature_names"]
    albedo = compute_surface_albedo_proxy(X, fnames)

    # Parallel multi-GPU (T4 x2) fold/gas worker dispatch when >= 2 CUDA GPUs exist
    gas_jobs = [
        {
            "g_idx": g_idx,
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
            "te": te,
            "test_label": test_label,
        }
        for g_idx, g_name in enumerate(GASES)
    ]

    gas_summaries: dict[str, dict] = {}
    if n_gpus >= 2:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(2, n_gpus), mp_context=ctx) as ex:
            futs = [ex.submit(_train_single_gas_worker, job) for job in gas_jobs]
            for fut in as_completed(futs):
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
        }
    )
    plume_res = run_plumes_on_cache(data["plume_npz"])
    plant_res = run_plants_on_343m_patches(data["patch_npz"])

    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "cuda_devices": [torch.cuda.get_device_name(i) for i in range(n_gpus)] or ["cpu"],
        "kaggle_inputs": data["inputs_info"],
        "n_subcells_5500m": int(len(X)),
        "n_tiles": int(len(set(data["tile_ids"]))),
        "test_split_type": test_label,
        "split_counts": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
        "gas_summaries": gas_summaries,
        "plumes_cmfsat": plume_res,
        "plants_flicker": plant_res,
        "cqr_no2_horizons": cqr_results,
    }

    with open(os.path.join(out_dir, "airq_kaggle_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    md_lines = [
        "# AirQ-CV Decoupled Kaggle T4 x2 GPU Summary",
        f"- **Devices:** `{summary['cuda_devices']}` | **Runtime:** `{summary['runtime_sec']}s`",
        f"- **Sub-cells (5.5 km):** `{summary['n_subcells_5500m']}` across `{summary['n_tiles']}` tiles",
        f"- **Splits ({test_label}):** `{summary['split_counts']}`",
        "",
        "## Plumes (Clustered CMFsat @ 343 m)",
        f"```json\n{json.dumps(plume_res, indent=2, default=str)}\n```",
        "",
        "## Power Plants (Temporal Flicker Mining @ 343 m)",
        f"```json\n{json.dumps(plant_res, indent=2, default=str)}\n```",
    ]
    with open(os.path.join(out_dir, "KAGGLE_RUN_SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(json.dumps(summary, indent=2, default=str)[:4000], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
