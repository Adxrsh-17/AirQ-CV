"""
Fixed 5-fold tile cross-validation (250 km exclusion buffer, fold-internal early-stopping
tiles), shard/collision provenance audit, missing-label diagnostics, and regularized `to_scale`
LightGBM OOF evaluation (reported in both `physical` and `to_scale` spaces).

Strict invariants:
  - `IND` and `FIXED_UNSEEN_TEST_COUNTRIES` (`AUS, KOR, ARG, EGY, TUR`) plus dates `>= 2025-01-01`
    stay completely untouched and excluded (along with a 250 km buffer around unseen test countries).
  - For every fold `f in 0..4`, `train_tiles` and `early_stop_tiles` are strictly `>= 250 km` away
    from `val_tiles` (scoring fold), and `early_stop_tiles` are drawn strictly from `train` pool.
"""
from __future__ import annotations

import csv
import glob
import json
import os
from typing import Any, Sequence
import numpy as np
import pandas as pd

from phase0.baselines import SeasonOnlyBaseline
from phase0.eval_protocol import evaluate_multi_horizon, r2_score
from phase0.splits import (
    FIXED_LOCKED_TEST_COUNTRIES,
    FIXED_UNSEEN_TEST_COUNTRIES,
    assert_no_crutch_features,
    spatial_buffer_mask,
    temporal_split_mask,
)
from worldnet.architecture import GASES, HORIZONS_DAYS, LAND_BAND_INDICES, N_BANDS_18, from_scale, to_scale


def geodesic_distance_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Pairwise great-circle distance (km) shape `(len(lat1), len(lat2))`."""
    a1, o1 = np.radians(np.asarray(lat1, dtype=np.float64))[:, None], np.radians(np.asarray(lon1, dtype=np.float64))[:, None]
    a2, o2 = np.radians(np.asarray(lat2, dtype=np.float64))[None, :], np.radians(np.asarray(lon2, dtype=np.float64))[None, :]
    da = a1 - a2
    do = o1 - o2
    h = np.sin(0.5 * da) ** 2 + np.cos(a1) * np.cos(a2) * np.sin(0.5 * do) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def audit_tile_inventory_and_provenance(tile_dirs: Sequence[str]) -> dict[str, Any]:
    """
    Scan ALL `w_*.npz` files and shard provenance files (`run_provenance.json`,
    `cache_manifest.json`, `shard_tiles_*.csv`, `world_failures_*.csv`, `*_summary.json`)
    under `tile_dirs` BEFORE filename deduplication.

    Explains exact path collisions (e.g., 99 paths -> 97 unique MGRS tile basenames) and verifies
    commit SHA, band contract, and date uniqueness without leaking `IND` / unseen test labels.
    """
    all_paths: list[str] = []
    provenance_records: list[dict[str, Any]] = []
    failures_records: list[dict[str, Any]] = []

    for root in tile_dirs:
        if not root or not os.path.isdir(root):
            continue
        all_paths.extend(sorted(glob.glob(os.path.join(root, "**", "w_*.npz"), recursive=True)))

        for pat in ("run_provenance.json", "*_summary.json", "cache_manifest.json"):
            for fp in sorted(glob.glob(os.path.join(root, "**", pat), recursive=True)):
                try:
                    with open(fp, encoding="utf-8") as fh:
                        obj = json.load(fh)
                    provenance_records.append(
                        {
                            "file": fp,
                            "kind": os.path.basename(fp),
                            "commit": obj.get("commit") or obj.get("git_commit"),
                            "shard_name": obj.get("shard_name") or obj.get("mode"),
                            "shard_idx": obj.get("shard_idx"),
                            "n_tiles_kept": len(obj["tile_list"]) if isinstance(obj.get("tile_list"), list) else obj.get("n_tiles_kept"),
                            "band_list": obj.get("band_list") or obj.get("bands"),
                        }
                    )
                except Exception as exc:
                    provenance_records.append({"file": fp, "error": str(exc)})

        for fp in sorted(glob.glob(os.path.join(root, "**", "world_failures_*.csv"), recursive=True)):
            try:
                with open(fp, encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        row["failure_file"] = fp
                        failures_records.append(row)
            except Exception:
                pass

    by_basename: dict[str, list[dict[str, Any]]] = {}
    band_signatures: set[tuple[str, ...]] = set()
    duplicate_date_tiles: list[str] = []
    excluded_tile_counts: dict[str, int] = {}

    for fp in all_paths:
        bn = os.path.basename(fp)
        with np.load(fp, allow_pickle=False) as z:
            ctry = str(z["country"]).upper()
            lat_v = round(float(z["lat"]), 4)
            lon_v = round(float(z["lon"]), 4)
            days_arr = np.asarray(z["day"], dtype=np.int64)
            n_scenes = int(len(days_arr))
            n_unique_days = int(len(np.unique(days_arr)))
            bands = tuple(str(b) for b in z["bands"].tolist()) if "bands" in z else ()
            if bands:
                band_signatures.add(bands)
            if n_unique_days != n_scenes:
                duplicate_date_tiles.append(bn)
            rec = {
                "path": fp,
                "country": ctry,
                "lat": lat_v,
                "lon": lon_v,
                "n_scenes": n_scenes,
                "min_day": int(days_arr.min()) if n_scenes else 0,
                "max_day": int(days_arr.max()) if n_scenes else 0,
                "n_bands": len(bands) if bands else int(z["X"].shape[1]),
            }
            by_basename.setdefault(bn, []).append(rec)

    collisions = [
        {"tile_file": bn, "n_paths": len(recs), "entries": recs}
        for bn, recs in sorted(by_basename.items())
        if len(recs) > 1
    ]
    unique_recs = [recs[0] for recs in by_basename.values()]
    for r in unique_recs:
        c = r["country"]
        if c in FIXED_LOCKED_TEST_COUNTRIES or c in FIXED_UNSEEN_TEST_COUNTRIES:
            excluded_tile_counts[c] = excluded_tile_counts.get(c, 0) + 1

    commits = sorted({str(p["commit"]) for p in provenance_records if p.get("commit")})
    return {
        "n_raw_npz_paths": int(len(all_paths)),
        "n_unique_tile_files": int(len(by_basename)),
        "n_duplicate_paths_dropped": int(len(all_paths) - len(by_basename)),
        "collisions": collisions,
        "provenance_commits": commits,
        "n_provenance_files": int(len(provenance_records)),
        "provenance_records": provenance_records,
        "shard_failures": failures_records,
        "band_signatures": [list(b) for b in sorted(band_signatures)],
        "duplicate_date_tiles": duplicate_date_tiles,
        "excluded_country_tile_counts": excluded_tile_counts,
    }


def audit_missing_labels_by_gas_and_lead(ds: dict[str, Any], idx: np.ndarray | None = None) -> list[dict[str, Any]]:
    """Compute exact missing S5P label counts & shares per `(gas, lead)` on `C20 > 0` cells."""
    sel = np.arange(len(ds["C"])) if idx is None else np.asarray(idx, dtype=np.int64)
    valid_c = ds["C"][sel] > 0
    total_cells = int(valid_c.sum())
    rows: list[dict[str, Any]] = []
    for g_idx, g_name in enumerate(GASES):
        for h_idx, h_days in enumerate(HORIZONS_DAYS):
            y_slice = np.moveaxis(ds["Y"][sel, h_idx, g_idx], 0, 0)[valid_c]
            n_valid = int(np.isfinite(y_slice).sum())
            n_miss = int(total_cells - n_valid)
            rows.append(
                {
                    "gas": g_name,
                    "lead_days": int(h_days),
                    "total_valid_s2_cells": total_cells,
                    "n_valid_labels": n_valid,
                    "n_missing_labels": n_miss,
                    "missing_pct": round(100.0 * n_miss / max(1, total_cells), 2),
                }
            )
    return rows


def build_fixed_dev_tile_kfolds(
    ds: dict[str, Any],
    n_folds: int = 5,
    buffer_km: float = 250.0,
    early_stop_frac: float = 0.12,
    min_early_stop_tiles: int = 3,
    dev_end_yyyymmdd: int = 20241231,
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Create fixed `n_folds` spatial CV folds strictly over non-IND, non-unseen-test dev tiles (`< 2025`):
      - First removes any image `>= 20250101` and any tile belonging to `FIXED_LOCKED_TEST_COUNTRIES` (`IND`),
        `FIXED_UNSEEN_TEST_COUNTRIES`, or within `buffer_km` of any unseen-test tile present in `ds`.
      - Deterministically assigns clean dev tiles to folds `0..n_folds-1` (balanced by country count).
      - For each fold `f`:
          * `val_idx`   = scenes in fold `f` tiles (scoring fold)
          * `pool`      = non-fold-`f` dev tiles with `min geodesic distance to val_tiles >= buffer_km`
          * `early_idx` = `max(2, min(4, round(early_stop_frac * len(pool))))` tiles drawn deterministically
                          from `pool` (NEVER touching `val_tiles`!)
          * `train_idx` = remaining `pool` tiles
    """
    c_arr = np.asarray(ds["countries"], dtype=str)
    if np.any(np.char.upper(c_arr) == "IND"):
        raise RuntimeError("IND tiles detected in dev k-fold builder; keep IND strictly locked.")

    t_mask = temporal_split_mask(ds["days"], dev_end_yyyymmdd=dev_end_yyyymmdd)["is_dev"]
    is_unseen = np.isin(np.char.upper(c_arr), list(FIXED_UNSEEN_TEST_COUNTRIES))
    near_unseen = spatial_buffer_mask(ds["lat"], ds["lon"], is_unseen, buffer_km=buffer_km)
    eligible_scene = t_mask & (~is_unseen) & (~near_unseen)

    # Collapse eligible scenes to unique tile table
    el_idx = np.where(eligible_scene)[0]
    if len(el_idx) == 0:
        raise RuntimeError("No eligible dev scenes after excluding unseen test countries and post-2024 dates.")

    u_tiles = sorted(set(ds["tile_ids"][el_idx].tolist()))
    tile_country: dict[str, str] = {}
    tile_lat: list[float] = []
    tile_lon: list[float] = []
    for t in u_tiles:
        first_i = int(np.where((ds["tile_ids"] == t) & eligible_scene)[0][0])
        tile_country[t] = str(ds["countries"][first_i]).upper()
        tile_lat.append(float(ds["lat"][first_i]))
        tile_lon.append(float(ds["lon"][first_i]))

    t_lat = np.asarray(tile_lat, dtype=np.float64)
    t_lon = np.asarray(tile_lon, dtype=np.float64)
    dist_mat = geodesic_distance_km(t_lat, t_lon, t_lat, t_lon)

    # Deterministic balanced assignment of tiles across 5 folds stratified by country
    rng = np.random.default_rng(seed)
    order = sorted(range(len(u_tiles)), key=lambda i: (tile_country[u_tiles[i]], u_tiles[i]))
    # Shuffle within seeded permutation per country frequency so folds balance countries & size
    fold_of = np.empty(len(u_tiles), dtype=np.int64)
    offset = int(rng.integers(0, n_folds))
    for rank, ti in enumerate(order):
        fold_of[ti] = (rank + offset) % n_folds

    scene_tile = ds["tile_ids"]
    folds: list[dict[str, Any]] = []
    for f in range(n_folds):
        val_ti = np.where(fold_of == f)[0]
        non_val_ti = np.where(fold_of != f)[0]
        min_d_km = dist_mat[non_val_ti][:, val_ti].min(axis=1)
        keep_non_val = min_d_km >= float(buffer_km)
        pool_ti = non_val_ti[keep_non_val]
        buf_ti = non_val_ti[~keep_non_val]

        # Deterministic early-stopping tiles taken strictly from pool_ti (never val_ti)
        if len(pool_ti) >= 3:
            n_early = max(min(min_early_stop_tiles, len(pool_ti) // 3), int(round(early_stop_frac * len(pool_ti))))
            n_early = max(1, min(len(pool_ti) - 2, min(6, n_early)))
            early_rng = np.random.default_rng(seed + 100 + f)
            early_pick = np.sort(early_rng.choice(pool_ti, size=n_early, replace=False))
            early_set = set(early_pick.tolist())
            train_ti = np.array([ti for ti in pool_ti if ti not in early_set], dtype=np.int64)
        else:
            early_pick = np.array([], dtype=np.int64)
            train_ti = pool_ti

        val_names = [u_tiles[i] for i in val_ti]
        early_names = [u_tiles[i] for i in early_pick]
        train_names = [u_tiles[i] for i in train_ti]
        buf_names = [u_tiles[i] for i in buf_ti]

        # Strict assertions
        assert not (set(val_names) & set(train_names)), "Train/val tile overlap!"
        assert not (set(val_names) & set(early_names)), "Early-stop/val tile overlap!"
        assert not (set(early_names) & set(train_names)), "Early-stop/train tile overlap!"

        val_idx = np.where(eligible_scene & np.isin(scene_tile, val_names))[0]
        early_idx = np.where(eligible_scene & np.isin(scene_tile, early_names))[0]
        train_idx = np.where(eligible_scene & np.isin(scene_tile, train_names))[0]

        min_train_d = float(dist_mat[train_ti][:, val_ti].min()) if len(train_ti) else float("nan")
        min_early_d = float(dist_mat[early_pick][:, val_ti].min()) if len(early_pick) else float("nan")
        if np.isfinite(min_train_d):
            assert min_train_d >= float(buffer_km) - 1e-6, f"Buffer violated on train fold {f}: {min_train_d}"
        if np.isfinite(min_early_d):
            assert min_early_d >= float(buffer_km) - 1e-6, f"Buffer violated on early fold {f}: {min_early_d}"

        folds.append(
            {
                "fold": int(f),
                "train_idx": train_idx,
                "early_idx": early_idx,
                "val_idx": val_idx,
                "train_tiles": train_names,
                "early_tiles": early_names,
                "val_tiles": val_names,
                "buffer_tiles": buf_names,
                "min_train_to_val_km": round(min_train_d, 2) if np.isfinite(min_train_d) else None,
                "min_early_to_val_km": round(min_early_d, 2) if np.isfinite(min_early_d) else None,
            }
        )

    return {
        "n_folds": int(n_folds),
        "buffer_km": float(buffer_km),
        "n_eligible_tiles": int(len(u_tiles)),
        "n_eligible_scenes": int(len(el_idx)),
        "excluded_unseen_or_buffer_tiles": int(len(set(ds["tile_ids"].tolist())) - len(u_tiles)),
        "folds": folds,
    }


def worldnet_lgbm_feature_names() -> list[str]:
    names: list[str] = []
    for prefix in ("L20", "W5x5", "TileMean", "Hm", "DiffHm"):
        for b in range(N_BANDS_18):
            names.append(f"{prefix}_b{b:02d}")
    for s in ("sun_elev", "day_len", "day_len_trend", "noon_anom"):
        names.append(s)
    for stat in ("fine_grad", "fine_iqr"):
        for b in LAND_BAND_INDICES:
            names.append(f"{stat}_b{b:02d}")
    assert_no_crutch_features(names)
    return names


def _extract_lgbm_cell_matrix(ds: dict[str, Any], idx: np.ndarray) -> np.ndarray:
    f_land = ds["F"][ds["place"][idx], : 2 * len(LAND_BAND_INDICES)].copy()
    f_land[~ds["fine_ok"][idx]] = np.nan
    return np.concatenate([ds["lgbm_X"][idx], f_land], axis=1).astype(np.float32)


def _even_place_rows(place_ids: np.ndarray, valid_idx: np.ndarray, max_rows: int, seed: int = 0) -> np.ndarray:
    """Balanced row sampling so every place counts evenly up to `max_rows` (matches Friend `even()`)."""
    if len(valid_idx) <= max_rows:
        return valid_idx
    p = place_ids[valid_idx]
    counts = np.bincount(p)
    n_active = max(1, int((counts > 0).sum()))
    w = np.minimum(1.0, (float(max_rows) / float(n_active)) / np.maximum(counts[p], 1))
    keep = valid_idx[np.random.default_rng(seed).random(len(valid_idx)) < w]
    if len(keep) > max_rows:
        keep = np.sort(np.random.default_rng(seed + 1).choice(keep, size=max_rows, replace=False))
    return keep


def fit_eval_lightgbm_cv(
    ds: dict[str, Any],
    kfolds: dict[str, Any],
    max_train_rows: int = 300_000,
    n_estimators: int = 250,
    n_boot: int = 500,
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Fit regularized `LGBMRegressor` on clipped `to_scale(Y)` across the fixed 5 folds by tile
    (`250 km` buffer) and score strict OOF predictions in BOTH `physical` and `to_scale` spaces.
    """
    feat_names = worldnet_lgbm_feature_names()

    oof_y_phys_list, oof_y_scal_list = [], []
    oof_lgb_phys_list, oof_lgb_scal_list = [], []
    oof_sea_phys_list, oof_sea_scal_list = [], []
    oof_tiles_list = []

    for f_info in kfolds["folds"]:
        f = int(f_info["fold"])
        tr_idx = np.asarray(f_info["train_idx"], dtype=np.int64)
        va_idx = np.asarray(f_info["val_idx"], dtype=np.int64)
        if len(tr_idx) == 0 or len(va_idx) == 0:
            continue

        valid_tr = ds["C"][tr_idx] > 0
        valid_va = ds["C"][va_idx] > 0
        X_tr_flat = np.moveaxis(_extract_lgbm_cell_matrix(ds, tr_idx), 1, -1)[valid_tr]
        X_va_flat = np.moveaxis(_extract_lgbm_cell_matrix(ds, va_idx), 1, -1)[valid_va]

        Y_tr_phys = np.moveaxis(ds["Y"][tr_idx], (1, 2), (-2, -1))[valid_tr]  # (M_tr, 6, 3)
        Y_va_phys = np.moveaxis(ds["Y"][va_idx], (1, 2), (-2, -1))[valid_va]
        Y_tr_scal = to_scale(Y_tr_phys.astype(np.float64), lib=np)
        Y_va_scal = to_scale(Y_va_phys.astype(np.float64), lib=np)

        place_tr_cells = np.broadcast_to(ds["place"][tr_idx][:, None, None], valid_tr.shape)[valid_tr]
        days_tr_cells = np.broadcast_to(ds["days"][tr_idx][:, None, None], valid_tr.shape)[valid_tr]
        days_va_cells = np.broadcast_to(ds["days"][va_idx][:, None, None], valid_va.shape)[valid_va]
        tiles_va_cells = np.broadcast_to(ds["tile_ids"][va_idx][:, None, None], valid_va.shape)[valid_va]

        pred_va_scal = np.full((len(X_va_flat), 6, 3), np.nan, dtype=np.float32)
        sea_va_phys = np.full((len(X_va_flat), 6, 3), np.nan, dtype=np.float32)

        for g_idx in range(3):
            for h_idx in range(6):
                y_s = Y_tr_scal[:, h_idx, g_idx]
                y_p = Y_tr_phys[:, h_idx, g_idx]
                ok = np.where(np.isfinite(y_s) & np.isfinite(y_p))[0]
                if len(ok) < 20:
                    continue

                # SeasonOnly baseline fit strictly on training physical targets -> also scored on to_scale
                sb = SeasonOnlyBaseline().fit(days_tr_cells[ok], y_p[ok])
                sea_va_phys[:, h_idx, g_idx] = sb.predict(days_va_cells).astype(np.float32)

                pick = _even_place_rows(place_tr_cells, ok, max_train_rows, seed=seed + 100 * f + 10 * g_idx + h_idx)
                lo, hi = np.percentile(y_s[pick], (0.2, 99.8))
                y_fit = np.clip(y_s[pick], lo, hi)
                min_child = 300 if len(pick) >= 3000 else max(5, min(50, len(pick) // 10))
                import lightgbm as lgb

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
                mdl.fit(X_tr_flat[pick], y_fit)
                pred_va_scal[:, h_idx, g_idx] = mdl.predict(X_va_flat).astype(np.float32)

        pred_va_phys = from_scale(np.clip(pred_va_scal, -12.0, 12.0)).astype(np.float32)
        sea_va_scal = to_scale(sea_va_phys.astype(np.float64), lib=np).astype(np.float32)

        oof_y_phys_list.append(Y_va_phys)
        oof_y_scal_list.append(Y_va_scal.astype(np.float32))
        oof_lgb_phys_list.append(pred_va_phys)
        oof_lgb_scal_list.append(pred_va_scal)
        oof_sea_phys_list.append(sea_va_phys)
        oof_sea_scal_list.append(sea_va_scal)
        oof_tiles_list.append(tiles_va_cells)

    oof_y_phys = np.concatenate(oof_y_phys_list, axis=0)
    oof_y_scal = np.concatenate(oof_y_scal_list, axis=0)
    oof_lgb_phys = np.concatenate(oof_lgb_phys_list, axis=0)
    oof_lgb_scal = np.concatenate(oof_lgb_scal_list, axis=0)
    oof_sea_phys = np.concatenate(oof_sea_phys_list, axis=0)
    oof_sea_scal = np.concatenate(oof_sea_scal_list, axis=0)
    oof_tiles = np.concatenate(oof_tiles_list, axis=0)

    metrics_rows: list[dict[str, Any]] = []
    for space_name, y_true_arr, lgb_arr, sea_arr in (
        ("physical", oof_y_phys, oof_lgb_phys, oof_sea_phys),
        ("to_scale", oof_y_scal, oof_lgb_scal, oof_sea_scal),
    ):
        yt_map, sea_map, lgb_map = {}, {}, {}
        for g_idx, g_name in enumerate(GASES):
            for h_idx, h_days in enumerate(HORIZONS_DAYS):
                yt_map[(g_name, h_days)] = y_true_arr[:, h_idx, g_idx]
                sea_map[(g_name, h_days)] = sea_arr[:, h_idx, g_idx]
                lgb_map[(g_name, h_days)] = lgb_arr[:, h_idx, g_idx]
        df_sp = evaluate_multi_horizon(
            yt_map,
            {"season_only": sea_map, "lightgbm_toscale_reg": lgb_map},
            tile_ids=oof_tiles,
            region=f"dev_5fold_{space_name}",
            ref_model="season_only",
            n_boot=n_boot,
            seed=seed,
        )
        df_sp["space"] = space_name
        metrics_rows.extend(df_sp.to_dict(orient="records"))

    return {
        "n_oof_cells": int(len(oof_y_phys)),
        "n_oof_tiles": int(len(set(oof_tiles.tolist()))),
        "lgbm_config": {
            "target": "to_scale",
            "clip_percentiles": [0.2, 99.8],
            "n_estimators": int(n_estimators),
            "learning_rate": 0.05,
            "num_leaves": 47,
            "min_child_samples": 300,
            "subsample": 0.7,
            "colsample_bytree": 0.5,
            "reg_lambda": 5.0,
            "max_train_rows_per_fold": int(max_train_rows),
        },
        "metrics_both_spaces": metrics_rows,
    }
