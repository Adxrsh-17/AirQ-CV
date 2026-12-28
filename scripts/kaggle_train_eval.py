#!/usr/bin/env python3
"""
AirQ-CV Unified Phase 0-6 GPU Training & Verification Runner (Kaggle T4 / Cloud).

Runs on real Sentinel-2 (L2A + L1C) + signed Sentinel-5P supervision:
  1. Audits mounted `/kaggle/input` caches & extracts curated multi-country `w_*.npz` tiles
     (via LandUse `s2_bands13_extract.py` + `world_extract.py` public AWS/GCP COGs).
  2. Executes Phase 0 splits (`IND` / TN strictly locked, 250 km border buffer, forward time split).
  3. Runs Branch 2 (Steinmann et al. 2024): ERM vs Group DRO + Conflict Reweighting + Perturbation suite.
  4. Runs Branch 3 (Funk et al. 2001): Clustered CMFsat (`k=12`, wind-free same-tile reference contrast).
  5. Runs Branch 4 (Jin et al. 2018): Temporal-flicker Hard Negative/Positive mining + weighted BCE retrain.
  6. Runs Branch 5 (Kshirsagar et al. 2026): Geographic bias audit + Deep CORAL + Negative-transfer guard.
  7. Runs Branch 6 (Romano et al. 2019): Multi-horizon Split CQR (`80%` & `95%` coverage + widths).
  8. Saves `/kaggle/working/airq_kaggle_results.json` and `/kaggle/working/KAGGLE_RUN_SUMMARY.md`.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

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
    season_basis,
)
from phase0.eval_protocol import evaluate_multi_horizon, r2_score
from phase0.splits import build_split_assignments
from plants import (
    DetectionBox,
    evaluate_plant_detection,
    mine_temporal_flickers,
    retrain_with_hard_examples,
)
from plants.flicker_mining import PlantHead
from plumes import NO2_BLUE_SIGNATURE, evaluate_plume_controls, no_wind_reference_contrast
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


CURATED_PLACES = [
    # Interleaved non-India dev/val countries first alongside locked IND/TN so mixed-country
    # coverage is guaranteed even under partial time budgets.
    ("plant_Riyadh", "SAU", 24.950, 47.065),
    ("plant_Matimba", "ZAF", -23.668, 27.613),
    ("plant_Janschwalde", "DEU", 51.835, 14.460),
    ("TN_Neyveli", "IND", 11.570, 79.450),
    ("plant_Scherer", "USA", 33.060, -83.805),
    ("plant_Tuoketuo", "CHN", 40.214, 111.358),
    ("urban_BRA", "BRA", -23.550, -46.630),
    ("TN_Mettur", "IND", 11.770, 77.814),
    ("clean_SAU", "SAU", 24.200, 45.800),
    ("clean_ZAF", "ZAF", -25.100, 26.200),
    ("clean_DEU", "DEU", 48.900, 10.900),
    ("TN_Chennai", "IND", 13.100, 80.250),
    ("clean_USA", "USA", 39.200, -89.500),
    ("clean_CHN", "CHN", 30.800, 114.900),
    ("clean_BRA", "BRA", -15.800, -47.900),
    ("IND_Vindhyachal", "IND", 24.098, 82.672),
]


def inspect_kaggle_inputs() -> dict:
    info = {"input_dirs": [], "tile_npz_v12": 0, "has_dualclock_cache": False, "has_tn_tifs": False}
    if not os.path.isdir("/kaggle/input"):
        return info
    info["input_dirs"] = sorted(os.listdir("/kaggle/input"))
    v12_hits = glob.glob("/kaggle/input/**/*.npz", recursive=True)
    info["tile_npz_v12"] = len(v12_hits)
    info["has_dualclock_cache"] = bool(glob.glob("/kaggle/input/**/s2_month.npy", recursive=True))
    info["has_tn_tifs"] = bool(glob.glob("/kaggle/input/**/s2_2*.tif", recursive=True))
    return info


def extract_curated_world_tiles(out_dir: str, nmax_scenes: int = 8, max_minutes: float = 16.0) -> list[dict]:
    """Use LandUse S2 (L2A+L1C) + signed S5P extractor to gather real multi-country w_*.npz tiles."""
    os.makedirs(out_dir, exist_ok=True)
    existing = sorted(glob.glob(os.path.join(out_dir, "w_*.npz")))
    if len(existing) >= 8:
        print(f"[world] Reusing {len(existing)} cached tiles in {out_dir}", flush=True)
        return [{"tile": os.path.basename(f)[2:-4], "cached": True} for f in existing]

    s2_src = os.path.join(REPO_ROOT, "LandUse", "scripts", "s2_bands13_extract.py")
    world_src = os.path.join(REPO_ROOT, "LandUse", "scripts", "world_extract.py")
    code = open(s2_src, encoding="utf-8").read().split('if __name__ == "__main__"')[0] + "\n" + open(
        world_src, encoding="utf-8"
    ).read().split('if __name__ == "__main__"')[0]

    ns: dict = {}
    exec(compile(code, "world_extract_combined.py", "exec"), ns)
    _, th = ns["places"](seed=0)
    stop = time.time() + max_minutes * 60.0

    results = []
    # Extract 3 tiles in parallel (matching LandUse/scripts/world_extract.py)
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [
            ex.submit(ns["world_tile"], (idx, kind, ctry, lat0, lon0, nmax_scenes, out_dir, th, stop, ()))
            for idx, (kind, ctry, lat0, lon0) in enumerate(CURATED_PLACES)
        ]
        for fut in as_completed(futs):
            n, res = fut.result()
            kind, ctry = CURATED_PLACES[n][0], CURATED_PLACES[n][1]
            print(f"[world] place={n + 1}/{len(CURATED_PLACES)} {kind} ({ctry}) -> {res}", flush=True)
            if isinstance(res, dict):
                results.append(res)
    return results


def load_real_world_stack(tile_dir: str) -> dict | None:
    """Load `w_*.npz` files preserving signed S5P across all 3 gases & 6 leads [0,5,15,30,60,120]."""
    files = sorted(glob.glob(os.path.join(tile_dir, "w_*.npz")))
    if len(files) < 4:
        return None

    feats_list, Y_list, countries, tile_ids, lats, lons, days = [], [], [], [], [], [], []
    raw_tiles = []
    for fpath in files:
        z = np.load(fpath, allow_pickle=False)
        if z["X"].shape[0] < 3:
            continue
        X_tile = z["X"].astype(np.float32) / 10000.0  # (T, 15, H, W)
        # Apply valid cloud mask (SCL 4,5,6,7) where available
        if "scl" in z:
            scl_ok = np.isin(z["scl"], (4, 5, 6, 7))[:, None, :, :]
            X_tile = np.where(scl_ok & (X_tile > 0), X_tile, np.nan)
        else:
            X_tile = np.where(X_tile > 0, X_tile, np.nan)

        spec_mean = np.nanmean(X_tile, axis=(-2, -1))  # (T, 15)
        if not np.isfinite(spec_mean).all():
            col_med = np.nanmedian(spec_mean, axis=0, keepdims=True)
            spec_mean = np.where(np.isfinite(spec_mean), spec_mean, np.nan_to_num(col_med, nan=0.1))

        # Signed S5P tile means: Y is (T, 6, 3, 20, 20) -> scale to umol/m2, umol/m2, mmol/m2
        Y_raw = z["Y"].astype(np.float64) * np.array([1e6, 1e6, 1e3])[None, None, :, None, None]
        Y_tile = np.nanmean(Y_raw, axis=(-2, -1)).astype(np.float32)  # (T, 6, 3)

        sb = season_basis(z["day"], k_harmonics=1)
        sun = np.nan_to_num(z["sun"].astype(np.float32), nan=50.0) / 45.0 - 1.0
        feat = np.column_stack([spec_mean, sb, sun[:, None]])

        n_t = len(Y_tile)
        t_name = os.path.basename(fpath)[2:-4]
        feats_list.append(feat)
        Y_list.append(Y_tile)
        countries.extend([str(z["country"])] * n_t)
        tile_ids.extend([t_name] * n_t)
        lats.extend([float(z["lat"])] * n_t)
        lons.extend([float(z["lon"])] * n_t)
        days.extend(list(z["day"]))
        raw_tiles.append(
            {
                "tile": t_name,
                "country": str(z["country"]),
                "X": z["X"],
                "scl": z["scl"] if "scl" in z else None,
                "P": z["P"] if "P" in z else np.zeros((20, 20), np.float32),
                "Y": Y_raw,
                "day": z["day"],
            }
        )

    if not feats_list:
        return None

    return {
        "X": np.vstack(feats_list).astype(np.float32),
        "Y": np.concatenate(Y_list, axis=0).astype(np.float32),  # (N, 6, 3)
        "feature_names": list(FEATURE_NAMES_S2_AUX),
        "countries": np.asarray(countries, dtype=str),
        "tile_ids": np.asarray(tile_ids, dtype=str),
        "lat": np.asarray(lats, dtype=np.float64),
        "lon": np.asarray(lons, dtype=np.float64),
        "days": np.asarray(days, dtype=np.int64),
        "raw_tiles": raw_tiles,
    }


def run_plumes_on_real_tiles(raw_tiles: list[dict]) -> dict:
    """Apply Funk et al. (2001) Clustered CMFsat (k=12) cleanly on real plant vs non-plant tiles."""
    plant_tiles = [t for t in raw_tiles if float(np.sum(t["P"])) >= 500.0 and t["X"].shape[0] >= 4]
    clean_tiles = [t for t in raw_tiles if float(np.sum(t["P"])) < 10.0 and t["X"].shape[0] >= 4]
    if not plant_tiles:
        return {"status": "skipped_no_real_plant_tile"}

    pt = plant_tiles[0]
    # L1C/L2A blue+vis+SWIR proxy stack: T1(12), B2(1), B3(2), B4(3), B8A(8), B11(10), B12(11)
    idxs = [12, 1, 2, 3, 8, 10, 11]
    X_raw = np.maximum(pt["X"][:, idxs].astype(np.float32) / 10000.0, 1e-4)
    L_stack = np.log(X_raw)
    contrast = no_wind_reference_contrast(L_stack, target_idx=0, surface_band_indices=(4, 5, 6), n_ref=3)
    # 4 blue/vis bands (T1, B2, B3, B4) per pixel
    Xp = contrast[:4].reshape(4, -1).T
    ok = np.isfinite(Xp).all(axis=1)
    Xp = Xp[ok]

    # Plume evaluation mask near plant cell center (upsampled 20x20 -> 320x320)
    P_up = np.repeat(np.repeat(pt["P"] >= 500.0, 16, axis=0), 16, axis=1).ravel()[ok]
    if not P_up.any():
        h = contrast.shape[1]
        yy, xx = np.ogrid[:h, :h]
        P_up = (((yy - h // 2) ** 2 + (xx - h // 2) ** 2) <= 24 ** 2).ravel()[ok]

    X_nonplant = None
    if clean_tiles:
        ct = clean_tiles[0]
        Lc = np.log(np.maximum(ct["X"][:, idxs].astype(np.float32) / 10000.0, 1e-4))
        cc = no_wind_reference_contrast(Lc, target_idx=0, surface_band_indices=(4, 5, 6), n_ref=3)
        Xc = cc[:4].reshape(4, -1).T
        okc = np.isfinite(Xc).all(axis=1)
        n_m = min(len(Xp), int(okc.sum()))
        if n_m >= 500:
            X_nonplant = Xc[okc][:n_m]

    metrics = evaluate_plume_controls(
        Xp,
        Xp[~P_up][: min(len(Xp), 6000)],
        P_up,
        X_nonplant_contrast=X_nonplant[: min(len(Xp), len(X_nonplant))] if X_nonplant is not None else None,
        signature_blue=NO2_BLUE_SIGNATURE,
        signature_placebo_swir=np.array([0.0, 0.0, -1.0, -1.0]),
        k=12,
        seed=0,
    )
    metrics["plant_tile"] = pt["tile"]
    metrics["n_pixels"] = int(len(Xp))
    return metrics


def run_plants_on_real_tiles(raw_tiles: list[dict]) -> dict:
    """Apply Jin et al. (2018) temporal-flicker mining across real 20x20 grid cells of tiles."""
    # Build per-date cell-level feature vectors & WRI plant labels (P >= 500 MW evaluation ground truth)
    X_cells, y_cells, tile_names = [], [], []
    dets_by_date: dict[int, list[DetectionBox]] = {}
    date_counter = 0

    for t in raw_tiles:
        T_len = t["X"].shape[0]
        if T_len < 4:
            continue
        # Pool 320x320 -> 20x20 grid (16x16 per cell) across all 15 bands
        x16 = t["X"].reshape(T_len, 15, 20, 16, 20, 16).mean(axis=(3, 5)).astype(np.float32) / 10000.0
        p_cell = (t["P"] >= 500.0).astype(np.int64)  # (20, 20)
        for ti in range(T_len):
            fv = x16[ti].reshape(15, 400).T  # (400, 15)
            X_cells.append(fv)
            y_cells.append(p_cell.ravel())
            tile_names.extend([t["tile"]] * 400)
            date_counter += 1

    if not X_cells or sum(int(y.sum()) for y in y_cells) == 0:
        return {"status": "skipped_no_positive_plant_cells"}

    X_all = np.nan_to_num(np.vstack(X_cells), nan=0.1).astype(np.float32)
    y_all = np.concatenate(y_cells).astype(np.int64)

    # Split disjoint tiles into train/val
    uniq_t = sorted(set(tile_names))
    tr_t = set(uniq_t[: max(1, len(uniq_t) * 2 // 3)])
    tr_m = np.asarray([tn in tr_t for tn in tile_names], dtype=bool)
    te_m = ~tr_m
    if y_all[tr_m].sum() == 0 or y_all[te_m].sum() == 0:
        tr_m = np.arange(len(y_all)) % 3 != 0
        te_m = ~tr_m

    mu = X_all[tr_m].mean(axis=0, keepdims=True)
    sd = np.maximum(X_all[tr_m].std(axis=0, keepdims=True), 1e-4)
    Z_tr = (X_all[tr_m] - mu) / sd
    Z_te = (X_all[te_m] - mu) / sd

    head = PlantHead(15, hidden=32)
    retrain_with_hard_examples(head, Z_tr, y_all[tr_m], epochs=50, lr=2e-3)
    with torch.no_grad():
        probs_before = torch.sigmoid(head(torch.from_numpy(Z_te))).numpy()
        probs_tr = torch.sigmoid(head(torch.from_numpy(Z_tr))).numpy()

    before_metrics = evaluate_plant_detection(y_all[te_m], probs_before)

    # Unsupervised multi-date flicker mining across consecutive frames of first multi-date tiles
    dets_by_date = {}
    d_idx = 0
    for t in raw_tiles[:6]:
        T_len = t["X"].shape[0]
        if T_len < 4:
            continue
        x16 = t["X"].reshape(T_len, 15, 20, 16, 20, 16).mean(axis=(3, 5)).astype(np.float32) / 10000.0
        for ti in range(min(T_len, 6)):
            fv = ((x16[ti].reshape(15, 400).T - mu) / sd).astype(np.float32)
            with torch.no_grad():
                sc = torch.sigmoid(head(torch.from_numpy(fv))).numpy()
            boxes = []
            for cell_i in np.where(sc >= 0.35)[0]:
                ry, cx = divmod(int(cell_i), 20)
                boxes.append(DetectionBox(d_idx, ry * 16.0, cx * 16.0, (ry + 1) * 16.0, (cx + 1) * 16.0, float(sc[cell_i]), fv[cell_i]))
            dets_by_date[d_idx] = boxes
            d_idx += 1

    mined = mine_temporal_flickers(dets_by_date, image_sequence=None, conf_thresh=0.45, window=4, iou_thresh=0.20)
    X_hn = np.array([b.feature_vec for b in mined.hard_negatives if b.feature_vec is not None], dtype=np.float32) if mined.hard_negatives else None
    X_hp = np.array([b.feature_vec for b in mined.hard_positives if b.feature_vec is not None], dtype=np.float32) if mined.hard_positives else None

    retrain_with_hard_examples(head, Z_tr, y_all[tr_m], X_hard_neg=X_hn, X_hard_pos=X_hp, epochs=35, lr=5e-4)
    with torch.no_grad():
        probs_after = torch.sigmoid(head(torch.from_numpy(Z_te))).numpy()
    after_metrics = evaluate_plant_detection(y_all[te_m], probs_after)

    return {
        "n_hard_negatives_mined": len(mined.hard_negatives),
        "n_hard_positives_mined": len(mined.hard_positives),
        "n_pseudo_positives": len(mined.pseudo_positives),
        "before_ap": before_metrics["ap"],
        "after_ap": after_metrics["ap"],
        "before_roc_auc": before_metrics["roc_auc"],
        "after_roc_auc": after_metrics["roc_auc"],
        "meets_ap_gate_025": after_metrics["meets_ap_gate_025"],
    }


def main() -> int:
    t0 = time.time()
    out_dir = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.join(REPO_ROOT, "runs", "kaggle_eval")
    os.makedirs(out_dir, exist_ok=True)
    world_dir = os.path.join(out_dir, "world_tiles")

    print(f"[GPU] CUDA available={torch.cuda.is_available()} count={torch.cuda.device_count()}", flush=True)
    if torch.cuda.is_available():
        print(f"[GPU] Device: {torch.cuda.get_device_name(0)}", flush=True)

    inputs_info = inspect_kaggle_inputs()
    print(f"[Inputs] {inputs_info}", flush=True)

    extracted = extract_curated_world_tiles(world_dir, nmax_scenes=6, max_minutes=28.0)
    data = load_real_world_stack(world_dir)
    if data is None:
        print("[ERROR] No real world tiles available; cannot run real satellite evaluation.", flush=True)
        return 1

    print(
        f"[Dataset] Real samples={len(data['X'])}, countries={sorted(set(data['countries']))}, tiles={len(set(data['tile_ids']))}",
        flush=True,
    )

    # Phase 0 locked splits (IND strictly held out in test_fold = 0; 250km border buffer)
    splits = build_split_assignments(
        countries=data["countries"],
        lat=data["lat"],
        lon=data["lon"],
        days=data["days"],
        n_folds=4,
        val_fold=1,
        locked_countries=("IND",),
        test_fold=0,
        buffer_km=250.0,
    )
    # Also evaluate locked IND across all available dates when IND test-time scenes >= 8
    ind_mask = (data["countries"] == "IND")
    tr = splits["train"]
    va = splits["val"]
    te = splits["locked_test"] if splits["locked_test"].sum() >= 8 else ind_mask
    if va.sum() < 4:
        # Fallback if dev countries collapsed into one fold: split non-IND tiles deterministically
        non_ind = ~ind_mask
        u_non = sorted(set(data["tile_ids"][non_ind]))
        val_t = set(u_non[: max(1, len(u_non) // 4)])
        va = non_ind & np.asarray([t in val_t for t in data["tile_ids"]])
        tr = non_ind & (~va)

    X, Y, days = data["X"], data["Y"], data["days"]
    fnames = data["feature_names"]
    albedo = compute_surface_albedo_proxy(X, fnames)

    # Multi-gas, multi-horizon evaluation (Branches 2 & 5 & 6)
    gas_summaries = {}
    for g_idx, g_name in enumerate(GASES):
        y_now = Y[:, 0, g_idx]  # same-day lead=0
        ok_tr = tr & np.isfinite(y_now)
        ok_te = te & np.isfinite(y_now)
        if ok_tr.sum() < 12 or ok_te.sum() < 6:
            gas_summaries[g_name] = {"status": "insufficient_samples", "n_tr": int(ok_tr.sum()), "n_te": int(ok_te.sum())}
            continue

        season_m = SeasonOnlyBaseline().fit(days[ok_tr], y_now[ok_tr])
        lgbm_m = LightGBMBandsBaseline(n_estimators=120, min_child_samples=10, random_state=0).fit(X[ok_tr], y_now[ok_tr], fnames)
        probe = SimplicityBiasProbe(alpha=5.0).fit(X[ok_tr], y_now[ok_tr], fnames)
        res_tr = probe.residuals(X[ok_tr], y_now[ok_tr])
        grp_ids, _ = assign_environment_groups(
            data["countries"][ok_tr],
            albedo[ok_tr],
            lat=data["lat"][ok_tr],
            albedo_bins=2,
            min_group_size=6,
            conflict_mask=(res_tr > float(np.quantile(res_tr, 0.80))),
        )
        sw = compute_shortcut_sample_weights(grp_ids, res_tr, group_power=0.75, conflict_boost=1.5)

        erm_m = GroupDROTrainer(GroupDROConfig(mode="erm", epochs=100, dropout=0.0, weight_decay=1e-3, brightness_jitter_std=0.0, seed=0)).fit(
            X[ok_tr], y_now[ok_tr], fnames, grp_ids
        )
        dro_m = GroupDROTrainer(GroupDROConfig(mode="group_dro", epochs=100, seed=0)).fit(
            X[ok_tr], y_now[ok_tr], fnames, grp_ids, sample_weights=sw
        )

        # Evaluate via Phase 0 protocol + 95% tile-block bootstrap CIs on locked IND
        df_ind = evaluate_multi_horizon(
            {(g_name, 0): y_now[ok_te]},
            {
                "season_only": {(g_name, 0): season_m.predict(days[ok_te])},
                "lightgbm_bands": {(g_name, 0): lgbm_m.predict(X[ok_te])},
                "spectral_erm": {(g_name, 0): erm_m.predict(X[ok_te])},
                "spectral_group_dro": {(g_name, 0): dro_m.predict(X[ok_te])},
            },
            tile_ids=data["tile_ids"][ok_te],
            region="locked_IND",
            ref_model="season_only",
            n_boot=400,
            seed=0,
        )

        # Branch 5: Deep CORAL using unlabeled validation region ONLY (never locked IND!)
        ok_va = va & np.isfinite(y_now)
        coral_report = {}
        if ok_va.sum() >= 6:
            coral_m = CORALDomainAdapter(CORALConfig(epochs=80, lambda_coral=0.5, seed=0)).fit(
                X[ok_tr], y_now[ok_tr], X[va], fnames
            )
            audit_before = per_region_bias_audit(y_now[ok_va], dro_m.predict(X[ok_va]), data["countries"][ok_va])
            audit_after = per_region_bias_audit(y_now[ok_va], coral_m.predict(X[ok_va]), data["countries"][ok_va])
            guard = negative_transfer_guard(audit_before, audit_after)
            coral_report = {
                "val_guard": guard,
                "locked_ind_coral_r2": r2_score(y_now[ok_te], coral_m.predict(X[ok_te])),
            }

        pert = run_perturbation_suite(dro_m.predict, X[ok_te], y_now[ok_te], fnames, data["tile_ids"][ok_te], days[ok_te])
        jit_before = brightness_jitter_sensitivity(erm_m.predict, X[ok_te], fnames)
        jit_after = brightness_jitter_sensitivity(dro_m.predict, X[ok_te], fnames)

        gas_summaries[g_name] = {
            "locked_ind_metrics": df_ind.to_dict(orient="records"),
            "brightness_jitter_before_rms": jit_before["max_rms_shift"],
            "brightness_jitter_after_rms": jit_after["max_rms_shift"],
            "perturbation_after_group_dro": pert.to_dict(orient="records"),
            "coral": coral_report,
        }

    # Branch 6: Multi-horizon Split CQR on NO2 across [0, 5, 15, 30, 60, 120] days
    Y_no2 = Y[:, :, 0]  # (N, 6)
    dev_m = tr | va
    cqr_results = []
    if dev_m.sum() >= 20 and te.sum() >= 6:
        cal = SplitCQRCalibrator(QuantileTrainerConfig(epochs=90, horizons=HORIZONS_DAYS, seed=0))
        cal.fit(X[dev_m], Y_no2[dev_m], fnames, tile_ids_dev=data["tile_ids"][dev_m], cal_frac=0.30)
        for h_i, h_days in enumerate(HORIZONS_DAYS):
            if not np.isfinite(Y_no2[te, h_i]).any():
                continue
            iv80 = cal.predict_interval(X[te], horizon_idx=h_i, nominal_coverage=0.80)
            iv95 = cal.predict_interval(X[te], horizon_idx=h_i, nominal_coverage=0.95)
            c80 = evaluate_coverage_with_bootstrap(Y_no2[te, h_i], iv80.q_lo, iv80.q_hi, data["tile_ids"][te], nominal=0.80, tol=0.02)
            c95 = evaluate_coverage_with_bootstrap(Y_no2[te, h_i], iv95.q_lo, iv95.q_hi, data["tile_ids"][te], nominal=0.95, tol=0.01)
            cqr_results.append({"lead_days": h_days, "cov80": c80, "cov95": c95})

    plume_res = run_plumes_on_real_tiles(data["raw_tiles"])
    plant_res = run_plants_on_real_tiles(data["raw_tiles"])

    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "kaggle_inputs": inputs_info,
        "tiles_extracted": len(extracted),
        "split_counts": {k: int(v.sum()) for k, v in splits.items() if k != "folds"},
        "gas_summaries": gas_summaries,
        "plumes_cmfsat": plume_res,
        "plants_flicker": plant_res,
        "cqr_no2_horizons": cqr_results,
    }

    json_path = os.path.join(out_dir, "airq_kaggle_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    md_lines = [
        "# AirQ-CV Kaggle GPU Run Summary",
        f"- **Device:** `{summary['cuda_device']}` | **Runtime:** `{summary['runtime_sec']}s`",
        f"- **World Tiles:** `{summary['tiles_extracted']}` | **Splits:** `{summary['split_counts']}`",
        "",
        "## Plumes (Clustered CMFsat)",
        f"```json\n{json.dumps(plume_res, indent=2, default=str)}\n```",
        "",
        "## Power Plants (Temporal Flicker Mining)",
        f"```json\n{json.dumps(plant_res, indent=2, default=str)}\n```",
    ]
    with open(os.path.join(out_dir, "KAGGLE_RUN_SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(json.dumps(summary, indent=2, default=str)[:4000], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
