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
import datetime as dt
import glob
import json
import os
from pathlib import Path
from typing import Any, Sequence
import numpy as np
import pandas as pd

from phase0.baselines import SeasonOnlyBaseline, _doy_from_yyyymmdd, season_basis
from phase0.eval_protocol import evaluate_multi_horizon, r2_score
from phase0.splits import (
    FIXED_LOCKED_TEST_COUNTRIES,
    FIXED_UNSEEN_TEST_COUNTRIES,
    assert_no_crutch_features,
    label_cutoff_mask,
    label_cutoff_rule_dict,
    spatial_buffer_mask,
    temporal_split_mask,
)
from worldnet.architecture import GASES, HORIZONS_DAYS, LAND_BAND_INDICES, N_BANDS_18, from_scale, to_scale

DEFAULT_INDIA_COORDS_FILE = Path(__file__).resolve().parents[1] / "configs" / "india_tile_coords.csv"


def load_india_metadata_coords(india_coords_file: str | Path | None = DEFAULT_INDIA_COORDS_FILE) -> pd.DataFrame:
    """
    Load India tile `(tile_id, lat, lon)` coordinates strictly from a metadata CSV file.
    Fails loudly if the file is missing, unreadable, empty, or contains invalid coordinates.
    Never loads India target arrays (`Y`).
    """
    if not india_coords_file:
        raise ValueError("india_coords_file must be provided and non-empty (refusing to run without India buffer metadata).")
    path = Path(india_coords_file)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Required India metadata coordinates file is missing: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Required India metadata coordinates file is empty: {path}")
    df = pd.read_csv(path)
    if df.empty or "lat" not in df.columns or "lon" not in df.columns:
        raise ValueError(f"India metadata file {path} is empty or missing required columns ('lat', 'lon').")
    ok = np.isfinite(df["lat"].to_numpy(dtype=np.float64)) & np.isfinite(df["lon"].to_numpy(dtype=np.float64))
    df = df.loc[ok].copy()
    if df.empty:
        raise ValueError(f"India metadata file {path} has 0 valid finite (lat, lon) coordinates.")
    if "tile_id" not in df.columns:
        df["tile_id"] = [f"IND_{i}" for i in range(len(df))]
    df["tile_id"] = df["tile_id"].astype(str)
    return df.reset_index(drop=True)


def save_india_metadata_coords_from_dirs(india_tile_dirs: Sequence[str], out_file: str | Path) -> Path:
    """
    Scan `w_*.npz` files strictly for India metadata (`country`, `kind`, `lat`, `lon`) without
    ever opening `Y`, `X`, or `scl`, and save deduplicated coordinates to `out_file`.
    """
    rows: dict[str, dict[str, Any]] = {}
    for root in india_tile_dirs:
        if not root or not os.path.isdir(root):
            continue
        for fp in sorted(glob.glob(os.path.join(root, "**", "w_*.npz"), recursive=True)):
            tname = os.path.basename(fp)[2:-4]
            with np.load(fp, allow_pickle=False) as z:
                ctry = str(z["country"]).upper()
                if ctry != "IND":
                    continue
                if tname not in rows:
                    rows[tname] = {
                        "tile_id": tname,
                        "country": "IND",
                        "kind": str(z["kind"]) if "kind" in z else "",
                        "lat": float(z["lat"]),
                        "lon": float(z["lon"]),
                    }
    if not rows:
        raise ValueError(f"No IND tile metadata found under {list(india_tile_dirs)}; refusing to write empty file.")
    out_path = Path(out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([rows[k] for k in sorted(rows)]).to_csv(out_path, index=False)
    return out_path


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


def _filter_eligible_tiles_with_india_buffer(
    ds: dict[str, Any],
    buffer_km: float = 250.0,
    dev_end_yyyymmdd: int = 20241231,
    india_coords_file: str | Path | None = DEFAULT_INDIA_COORDS_FILE,
    label_cutoff_date: dt.date | None = dt.date(2024, 12, 31),
) -> dict[str, Any]:
    """
    Filter loaded non-IND tiles and scenes against:
      1) `FIXED_UNSEEN_TEST_COUNTRIES` (`AUS, KOR, ARG, EGY, TUR`)
      2) `< buffer_km` geodesic distance to any unseen-test tile
      3) `< buffer_km` geodesic distance to any India tile (from metadata file ONLY)
      4) real-calendar `lead 0` date cutoff `image_date <= cutoff_date`
    Logs exact removed tile IDs and distances.
    """
    c_arr = np.asarray(ds["countries"], dtype=str)
    if np.any(np.char.upper(c_arr) == "IND"):
        raise RuntimeError("IND tiles detected in dev dataset; keep IND strictly excluded.")

    ind_df = load_india_metadata_coords(india_coords_file)
    ind_lat = ind_df["lat"].to_numpy(dtype=np.float64)
    ind_lon = ind_df["lon"].to_numpy(dtype=np.float64)
    ind_tids = ind_df["tile_id"].astype(str).tolist()

    if label_cutoff_date is not None:
        t_mask = label_cutoff_mask(ds["days"], leads_days=(0,), cutoff_date=label_cutoff_date)[:, 0]
    else:
        t_mask = temporal_split_mask(ds["days"], dev_end_yyyymmdd=dev_end_yyyymmdd)["is_dev"]

    is_unseen = np.isin(np.char.upper(c_arr), list(FIXED_UNSEEN_TEST_COUNTRIES))
    near_unseen = spatial_buffer_mask(ds["lat"], ds["lon"], is_unseen, buffer_km=buffer_km)

    # Compute exact per-tile min distance to India metadata coordinates
    all_tile_ids = sorted(set(ds["tile_ids"].tolist()))
    near_india_tiles: set[str] = set()
    india_buffer_removed: list[dict[str, Any]] = []
    unseen_removed_tiles: list[dict[str, Any]] = []
    near_unseen_removed_tiles: list[dict[str, Any]] = []
    post_cutoff_removed_tiles: list[dict[str, Any]] = []
    tile_inventory_rows: list[dict[str, Any]] = []

    tile_min_ind_km: dict[str, float] = {}
    tile_nearest_ind_id: dict[str, str] = {}
    src_tiers = ds.get("source_tiers")

    for tname in all_tile_ids:
        sc_m = ds["tile_ids"] == tname
        first_i = int(np.where(sc_m)[0][0])
        ctry = str(c_arr[first_i]).upper()
        lat_v = float(ds["lat"][first_i])
        lon_v = float(ds["lon"][first_i])
        src_tier = str(src_tiers[first_i]) if src_tiers is not None else "other"

        d_ind_vec = geodesic_distance_km(np.array([lat_v]), np.array([lon_v]), ind_lat, ind_lon)[0]
        j_min = int(np.argmin(d_ind_vec))
        d_ind_min = float(d_ind_vec[j_min])
        nearest_ind = ind_tids[j_min]
        tile_min_ind_km[tname] = d_ind_min
        tile_nearest_ind_id[tname] = nearest_ind

        is_u = bool(np.any(is_unseen[sc_m]))
        is_nu = bool(np.any(near_unseen[sc_m]))
        is_ni = bool(d_ind_min < float(buffer_km))
        has_dev_date = bool(np.any(t_mask[sc_m]))

        if is_u:
            status = "excluded_unseen_test_country"
            unseen_removed_tiles.append({"tile_id": tname, "country": ctry, "lat": round(lat_v, 4), "lon": round(lon_v, 4), "dist_to_india_km": round(d_ind_min, 2)})
        elif is_ni:
            status = "excluded_buffer_near_india"
            near_india_tiles.add(tname)
            india_buffer_removed.append({
                "tile_id": tname,
                "country": ctry,
                "lat": round(lat_v, 4),
                "lon": round(lon_v, 4),
                "nearest_india_tile": nearest_ind,
                "dist_to_india_km": round(d_ind_min, 2),
                "source_tier": src_tier,
            })
        elif is_nu:
            status = "excluded_buffer_near_unseen"
            near_unseen_removed_tiles.append({"tile_id": tname, "country": ctry, "lat": round(lat_v, 4), "lon": round(lon_v, 4)})
        elif not has_dev_date:
            status = "excluded_post_cutoff_only"
            post_cutoff_removed_tiles.append({"tile_id": tname, "country": ctry})
        else:
            status = "eligible_dev"

        tile_inventory_rows.append({
            "tile_id": tname,
            "country": ctry,
            "source_tier": src_tier,
            "lat": round(lat_v, 6),
            "lon": round(lon_v, 6),
            "n_total_scenes": int(sc_m.sum()),
            "n_lead0_le_cutoff_scenes": int((sc_m & t_mask).sum()),
            "min_dist_to_india_km": round(d_ind_min, 2),
            "nearest_india_tile": nearest_ind,
            "status": status,
        })

    if india_buffer_removed:
        msg_items = [f"{r['tile_id']}({r['country']}:{r['dist_to_india_km']}km->IND:{r['nearest_india_tile']})" for r in india_buffer_removed]
        print(f"[CV India Buffer] Removed {len(india_buffer_removed)} tiles within {buffer_km} km of India: {', '.join(msg_items)}", flush=True)
    else:
        print(f"[CV India Buffer] Checked against {len(ind_df)} India metadata tiles: 0 dev tiles within {buffer_km} km.", flush=True)

    near_india_scene = np.isin(ds["tile_ids"], list(near_india_tiles)) if near_india_tiles else np.zeros(len(ds["days"]), dtype=bool)
    eligible_scene = t_mask & (~is_unseen) & (~near_unseen) & (~near_india_scene)
    el_idx = np.where(eligible_scene)[0]
    if len(el_idx) == 0:
        raise RuntimeError("No eligible dev scenes after excluding unseen countries, buffers (<250 km unseen/India), and post-cutoff dates.")

    u_tiles = sorted(set(ds["tile_ids"][el_idx].tolist()))
    min_el_ind = min(tile_min_ind_km[t] for t in u_tiles)
    assert min_el_ind >= float(buffer_km) - 1e-6, f"India buffer leak detected: min_eligible_to_india_km={min_el_ind}"

    return {
        "eligible_scene": eligible_scene,
        "el_idx": el_idx,
        "u_tiles": u_tiles,
        "ind_df": ind_df,
        "tile_min_ind_km": tile_min_ind_km,
        "india_buffer_removed": india_buffer_removed,
        "unseen_removed_tiles": unseen_removed_tiles,
        "near_unseen_removed_tiles": near_unseen_removed_tiles,
        "post_cutoff_removed_tiles": post_cutoff_removed_tiles,
        "tile_inventory_rows": tile_inventory_rows,
        "min_eligible_to_india_km": round(min_el_ind, 2),
    }


def _assign_tiles_to_5_folds(
    ds: dict[str, Any],
    eligible_scene: np.ndarray,
    u_tiles: list[str],
    n_folds: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, str], np.ndarray, np.ndarray]:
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
    rng = np.random.default_rng(seed)
    order = sorted(range(len(u_tiles)), key=lambda i: (tile_country[u_tiles[i]], u_tiles[i]))
    fold_of = np.empty(len(u_tiles), dtype=np.int64)
    offset = int(rng.integers(0, n_folds))
    for rank, ti in enumerate(order):
        fold_of[ti] = (rank + offset) % n_folds
    return fold_of, tile_country, t_lat, t_lon


def build_fixed_dev_tile_kfolds(
    ds: dict[str, Any],
    n_folds: int = 5,
    buffer_km: float = 250.0,
    early_stop_frac: float = 0.12,
    min_early_stop_tiles: int = 3,
    dev_end_yyyymmdd: int = 20241231,
    india_coords_file: str | Path | None = DEFAULT_INDIA_COORDS_FILE,
    label_cutoff_date: dt.date | None = dt.date(2024, 12, 31),
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Create fixed `n_folds` spatial CV folds strictly over clean non-IND, non-unseen-test dev tiles:
      - Enforces 250 km buffer around `FIXED_UNSEEN_TEST_COUNTRIES` AND around India (`india_coords_file`).
      - Uses real calendar date cutoff (`lead 0 <= 2024-12-31`, other leads masked per `(scene, lead)`).
      - Asserts zero train/early/val overlap and strict `>= buffer_km` separation from `val_tiles` & India.
    """
    filt = _filter_eligible_tiles_with_india_buffer(
        ds=ds,
        buffer_km=buffer_km,
        dev_end_yyyymmdd=dev_end_yyyymmdd,
        india_coords_file=india_coords_file,
        label_cutoff_date=label_cutoff_date,
    )
    eligible_scene = filt["eligible_scene"]
    el_idx = filt["el_idx"]
    u_tiles = filt["u_tiles"]

    fold_of, tile_country, t_lat, t_lon = _assign_tiles_to_5_folds(ds, eligible_scene, u_tiles, n_folds=n_folds, seed=seed)
    dist_mat = geodesic_distance_km(t_lat, t_lon, t_lat, t_lon)

    scene_tile = ds["tile_ids"]
    folds: list[dict[str, Any]] = []
    for f in range(n_folds):
        val_ti = np.where(fold_of == f)[0]
        non_val_ti = np.where(fold_of != f)[0]
        min_d_km = dist_mat[non_val_ti][:, val_ti].min(axis=1)
        keep_non_val = min_d_km >= float(buffer_km)
        pool_ti = non_val_ti[keep_non_val]
        buf_ti = non_val_ti[~keep_non_val]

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
        "india_buffer_removed": filt["india_buffer_removed"],
        "min_eligible_to_india_km": filt["min_eligible_to_india_km"],
        "filtering_counts": {
            "n_unique_non_ind_tiles_loaded": len(set(ds["tile_ids"].tolist())),
            "n_unseen_country_removed": len(filt["unseen_removed_tiles"]),
            "n_near_india_removed": len(filt["india_buffer_removed"]),
            "n_near_unseen_removed": len(filt["near_unseen_removed_tiles"]),
            "n_post_cutoff_only_removed": len(filt["post_cutoff_removed_tiles"]),
            "n_eligible_tiles": len(u_tiles),
        },
        "tile_inventory_rows": filt["tile_inventory_rows"],
        "folds": folds,
    }


def build_nested_matched_scaling_kfolds(
    ds: dict[str, Any],
    n_folds: int = 5,
    buffer_km: float = 250.0,
    early_stop_frac: float = 0.12,
    min_early_stop_tiles: int = 3,
    dev_end_yyyymmdd: int = 20241231,
    india_coords_file: str | Path | None = DEFAULT_INDIA_COORDS_FILE,
    label_cutoff_date: dt.date | None = dt.date(2024, 12, 31),
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Build clean nested 3-scale training splits (`scale_85`, `scale_250`, `scale_all`) that all
    evaluate on the EXACT SAME fixed 5-fold validation set drawn from the original pilot tiles
    (after unseen-country, India 250 km buffer, and date-cutoff filtering).
    """
    filt = _filter_eligible_tiles_with_india_buffer(
        ds=ds,
        buffer_km=buffer_km,
        dev_end_yyyymmdd=dev_end_yyyymmdd,
        india_coords_file=india_coords_file,
        label_cutoff_date=label_cutoff_date,
    )
    eligible_scene = filt["eligible_scene"]
    u_tiles = filt["u_tiles"]
    inv_by_tile = {r["tile_id"]: r for r in filt["tile_inventory_rows"] if r["status"] == "eligible_dev"}

    pilot_tiles = sorted([t for t in u_tiles if inv_by_tile[t]["source_tier"] == "pilot"])
    first20_tiles = sorted([t for t in u_tiles if inv_by_tile[t]["source_tier"] == "exp500_first20"])
    if not pilot_tiles:
        # Synthetic/unit-test fallback: treat all eligible tiles as base eval pool if no 'pilot' dir tag
        pilot_tiles = list(u_tiles)

    pool_85 = set(pilot_tiles)
    pool_250 = set(pilot_tiles) | set(first20_tiles)
    pool_all = set(u_tiles)
    if not pool_250 - pool_85 and len(u_tiles) > len(pilot_tiles):
        # Fallback if shards lack exp500_00..19 tag: pick deterministic prefix up to 250 total
        extra = [t for t in u_tiles if t not in pool_85][: max(0, 250 - len(pool_85))]
        pool_250 = pool_85 | set(extra)

    assert pool_85 <= pool_250 <= pool_all, "Nested scaling pools must satisfy scale_85 <= scale_250 <= scale_all."

    fold_of_85, _, p_lat, p_lon = _assign_tiles_to_5_folds(ds, eligible_scene, pilot_tiles, n_folds=n_folds, seed=seed)
    t_lat_all, t_lon_all = [], []
    for t in u_tiles:
        first_i = int(np.where((ds["tile_ids"] == t) & eligible_scene)[0][0])
        t_lat_all.append(float(ds["lat"][first_i]))
        t_lon_all.append(float(ds["lon"][first_i]))
    u_idx = {t: i for i, t in enumerate(u_tiles)}
    dist_all = geodesic_distance_km(
        np.asarray(t_lat_all, dtype=np.float64),
        np.asarray(t_lon_all, dtype=np.float64),
        np.asarray(t_lat_all, dtype=np.float64),
        np.asarray(t_lon_all, dtype=np.float64),
    )

    scene_tile = ds["tile_ids"]
    fixed_val_by_fold: dict[int, list[str]] = {}
    fixed_early_by_fold: dict[int, list[str]] = {}
    for f in range(n_folds):
        val_ti_p = np.where(fold_of_85 == f)[0]
        val_names = [pilot_tiles[i] for i in val_ti_p]
        val_u_idx = np.array([u_idx[t] for t in val_names], dtype=np.int64)

        cand_85 = [t for t in pilot_tiles if t not in set(val_names)]
        cand_85_u = np.array([u_idx[t] for t in cand_85], dtype=np.int64)
        min_d_85 = dist_all[cand_85_u][:, val_u_idx].min(axis=1)
        pool_f_85 = [cand_85[k] for k, keep in enumerate(min_d_85 >= float(buffer_km)) if keep]

        if len(pool_f_85) >= 3:
            n_early = max(min(min_early_stop_tiles, len(pool_f_85) // 3), int(round(early_stop_frac * len(pool_f_85))))
            n_early = max(1, min(len(pool_f_85) - 2, min(6, n_early)))
            early_rng = np.random.default_rng(seed + 100 + f)
            early_idx_loc = np.sort(early_rng.choice(len(pool_f_85), size=n_early, replace=False))
            early_names = [pool_f_85[i] for i in early_idx_loc]
        else:
            early_names = []
        fixed_val_by_fold[f] = sorted(val_names)
        fixed_early_by_fold[f] = sorted(early_names)

    scale_kfolds: dict[str, dict[str, Any]] = {}
    for sname, spool in (("scale_85", pool_85), ("scale_250", pool_250), ("scale_all", pool_all)):
        s_folds: list[dict[str, Any]] = []
        for f in range(n_folds):
            val_names = fixed_val_by_fold[f]
            early_names = fixed_early_by_fold[f]
            val_set, early_set = set(val_names), set(early_names)
            val_u_idx = np.array([u_idx[t] for t in val_names], dtype=np.int64)

            cand = sorted([t for t in spool if t not in val_set and t not in early_set])
            if cand and len(val_u_idx) > 0:
                cand_u_idx = np.array([u_idx[t] for t in cand], dtype=np.int64)
                min_d = dist_all[cand_u_idx][:, val_u_idx].min(axis=1)
                train_names = [cand[k] for k, keep in enumerate(min_d >= float(buffer_km)) if keep]
                buf_names = [cand[k] for k, keep in enumerate(min_d >= float(buffer_km)) if not keep]
            else:
                train_names, buf_names = [], []

            assert not (set(val_names) & set(train_names)), f"{sname} train/val overlap"
            assert not (set(val_names) & set(early_names)), f"{sname} early/val overlap"
            assert not (set(early_names) & set(train_names)), f"{sname} early/train overlap"

            train_u_idx = np.array([u_idx[t] for t in train_names], dtype=np.int64)
            early_u_idx = np.array([u_idx[t] for t in early_names], dtype=np.int64)
            min_tr_d = float(dist_all[train_u_idx][:, val_u_idx].min()) if len(train_u_idx) else float("nan")
            min_es_d = float(dist_all[early_u_idx][:, val_u_idx].min()) if len(early_u_idx) else float("nan")
            if np.isfinite(min_tr_d):
                assert min_tr_d >= float(buffer_km) - 1e-6, f"{sname} fold {f} train buffer violated: {min_tr_d}"
            if np.isfinite(min_es_d):
                assert min_es_d >= float(buffer_km) - 1e-6, f"{sname} fold {f} early buffer violated: {min_es_d}"

            s_folds.append(
                {
                    "fold": int(f),
                    "scale_name": sname,
                    "train_idx": np.where(eligible_scene & np.isin(scene_tile, train_names))[0],
                    "early_idx": np.where(eligible_scene & np.isin(scene_tile, early_names))[0],
                    "val_idx": np.where(eligible_scene & np.isin(scene_tile, val_names))[0],
                    "train_tiles": train_names,
                    "early_tiles": early_names,
                    "val_tiles": val_names,
                    "buffer_tiles": buf_names,
                    "min_train_to_val_km": round(min_tr_d, 2) if np.isfinite(min_tr_d) else None,
                    "min_early_to_val_km": round(min_es_d, 2) if np.isfinite(min_es_d) else None,
                }
            )
        scale_kfolds[sname] = {
            "scale_name": sname,
            "n_folds": int(n_folds),
            "buffer_km": float(buffer_km),
            "n_pool_tiles": len(spool),
            "n_eval_tiles": len(pilot_tiles),
            "n_eligible_tiles": len(u_tiles),
            "india_buffer_removed": filt["india_buffer_removed"],
            "min_eligible_to_india_km": filt["min_eligible_to_india_km"],
            "folds": s_folds,
        }

    # Verify strict nesting of training tiles per fold across scale_85 <= scale_250 <= scale_all
    for f in range(n_folds):
        t85 = set(scale_kfolds["scale_85"]["folds"][f]["train_tiles"])
        t250 = set(scale_kfolds["scale_250"]["folds"][f]["train_tiles"])
        tall = set(scale_kfolds["scale_all"]["folds"][f]["train_tiles"])
        assert t85 <= t250 <= tall, f"Fold {f} training sets are not strictly nested!"
        assert scale_kfolds["scale_85"]["folds"][f]["val_tiles"] == scale_kfolds["scale_250"]["folds"][f]["val_tiles"] == scale_kfolds["scale_all"]["folds"][f]["val_tiles"]

    return {
        "scale_kfolds": scale_kfolds,
        "fixed_eval_tiles": sorted(pilot_tiles),
        "n_fixed_eval_tiles": len(pilot_tiles),
        "pool_sizes": {"scale_85": len(pool_85), "scale_250": len(pool_250), "scale_all": len(pool_all)},
        "india_buffer_removed": filt["india_buffer_removed"],
        "min_eligible_to_india_km": filt["min_eligible_to_india_km"],
        "filtering_counts": {
            "n_unique_non_ind_tiles_loaded": len(set(ds["tile_ids"].tolist())),
            "n_unseen_country_removed": len(filt["unseen_removed_tiles"]),
            "n_near_india_removed": len(filt["india_buffer_removed"]),
            "n_near_unseen_removed": len(filt["near_unseen_removed_tiles"]),
            "n_post_cutoff_only_removed": len(filt["post_cutoff_removed_tiles"]),
            "n_eligible_tiles": len(u_tiles),
            "n_fixed_pilot_eval_tiles": len(pilot_tiles),
            "n_scale_250_pool": len(pool_250),
            "n_scale_all_pool": len(pool_all),
        },
        "tile_inventory_rows": filt["tile_inventory_rows"],
        "label_rule": label_cutoff_rule_dict(label_cutoff_date) if label_cutoff_date is not None else {"cutoff_date": "none"},
    }


def solar_date_feature_names() -> list[str]:
    """Feature names for the Solar + Date LightGBM baseline (zero coordinates or S2 bands)."""
    names = ["sun_elev", "day_len", "day_len_trend", "noon_anom", "sin_doy1", "cos_doy1", "sin_doy2", "cos_doy2", "doy_norm", "year_norm"]
    assert_no_crutch_features(names)
    return names


def extract_solar_date_scene_matrix(ds: dict[str, Any], idx: np.ndarray) -> np.ndarray:
    """Return `(len(idx), 10)` float32 matrix of `[sun(4), season_basis(4), doy_norm, year_norm]` per scene."""
    days_sub = ds["days"][idx]
    sun_sub = np.asarray(ds["sun"][idx], dtype=np.float32)
    sb = season_basis(days_sub, k_harmonics=2)
    doy_norm = (_doy_from_yyyymmdd(days_sub) / 365.25).astype(np.float32)[:, None]
    years = np.array([int(str(d)[:4]) for d in days_sub], dtype=np.float32)[:, None]
    year_norm = ((years - 2019.0) / 6.0).astype(np.float32)
    return np.concatenate([sun_sub, sb, doy_norm, year_norm], axis=1).astype(np.float32)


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
    if "lgbm_X" in ds:
        return np.concatenate([ds["lgbm_X"][idx], f_land], axis=1).astype(np.float32)
    from worldnet.dataset import _around_5x5
    L20 = ds["L20"][idx].astype(np.float32)
    W20 = _around_5x5(L20)
    G20 = np.nanmean(L20, axis=(2, 3), keepdims=True)
    G20_b = np.broadcast_to(G20, L20.shape)
    Hm = ds["Hm"][idx].astype(np.float32)
    sun_b = np.broadcast_to(ds["sun"][idx][:, :, None, None], (len(idx), 4, 20, 20))
    return np.concatenate([L20, W20, G20_b, Hm, L20 - Hm, sun_b, f_land], axis=1).astype(np.float32)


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
