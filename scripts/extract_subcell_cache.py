#!/usr/bin/env python3
"""
Pack raw multi-country `w_*.npz` tiles into fast pre-processed caches (`subcells_5500m.npz` +
`plume_tiles_343m.npz`). WRI power-plant MW (`eval_plant_mw`) is preserved strictly for
evaluation only (never used as supervised training targets).
"""
from __future__ import annotations

import glob
import json
import os
from typing import Sequence
import numpy as np

from phase0.baselines import season_basis
from phase0.splits import select_nested_curve_tiers
from shortcuts.benchmark import FEATURE_NAMES_S2_18_AUX, FEATURE_NAMES_S2_AUX

S5P_SCALE = np.array([1e6, 1e6, 1e3], dtype=np.float64)
DEFAULT_MIN_VALID_FRAC = 0.50

# Pre-registered 343 m plume evaluation tiles fixed in advance from static `places(seed=0)`
# and WRI thermal power-plant capacity metadata (BEFORE inspecting any gas or plume values).
# Selection rule:
#   - Pilot (dev-only, TRAIN countries strictly — NO validation countries ITA/MAR/BRA/JPN/CAN
#     and NO unseen-test countries AUS/KOR/ARG/EGY/TUR and NO locked IND):
#     top 8 distinct-country WRI >=500 MW plant sites in `pilot100` + 8 distinct-country 0-MW non-plant controls.
#   - Locked IND (strictly evaluation-only inside separate `locked_ind` bundle):
#     top 2 TN thermal plant sites >=500 MW (`44PLT`, `43PHK`) + 2 IND 0-MW non-plant controls (`44RLU`, `44PKC`).
FIXED_PLUME_PILOT_PLANTS: tuple[str, ...] = (
    "39RVK",  # BHR plant (19765.0 MW, shard 3, slot 7)
    "50SKH",  # CHN plant (12129.0 MW, shard 3, slot 43)
    "17RNM",  # USA plant (9039.7 MW, shard 3, slot 99)
    "36SXA",  # ISR plant (7314.0 MW, shard 2, slot 26)
    "46QBM",  # BGD plant (5936.0 MW, shard 1, slot 5)
    "33UVR",  # CZE plant (4150.0 MW, shard 3, slot 87)
    "34TGQ",  # ROU plant (3862.0 MW, shard 3, slot 3)
    "34TDQ",  # SRB plant (3245.0 MW, shard 0, slot 36)
)
FIXED_PLUME_PILOT_CONTROLS: tuple[str, ...] = (
    "11TNL",  # USA 0-MW other (shard 3, slot 83)
    "47MRR",  # IDN 0-MW other (shard 0, slot 8)
    "36JVT",  # MOZ 0-MW other (shard 2, slot 10)
    "44UNV",  # KAZ 0-MW other (shard 3, slot 11)
    "31NCJ",  # TGO 0-MW other (shard 1, slot 13)
    "47RLH",  # MMR 0-MW other (shard 1, slot 21)
    "33TWJ",  # HRV 0-MW other (shard 3, slot 27)
    "33KVA",  # NAM 0-MW other (shard 0, slot 28)
)
FIXED_PLUME_PILOT_TILES: tuple[str, ...] = FIXED_PLUME_PILOT_PLANTS + FIXED_PLUME_PILOT_CONTROLS
FIXED_PLUME_PILOT_COUNTRIES: dict[str, str] = {
    "39RVK": "BHR", "50SKH": "CHN", "17RNM": "USA", "36SXA": "ISR",
    "46QBM": "BGD", "33UVR": "CZE", "34TGQ": "ROU", "34TDQ": "SRB",
    "11TNL": "USA", "47MRR": "IDN", "36JVT": "MOZ", "44UNV": "KAZ",
    "31NCJ": "TGO", "47RLH": "MMR", "33TWJ": "HRV", "33KVA": "NAM",
}

# Locked IND plume tiles are strictly evaluation-only and never mixed into pilot training/tuning.
FIXED_PLUME_LOCKED_IND_EVAL_ONLY_PLANTS: tuple[str, ...] = (
    "44PLT",  # IND/TN Neyveli plant (4991.3 MW, shard 0, place 0) [EVALUATION-ONLY]
    "43PHK",  # IND/TN Tuticorin plant (3550.0 MW, shard 0, place 2) [EVALUATION-ONLY]
)
FIXED_PLUME_LOCKED_IND_EVAL_ONLY_CONTROLS: tuple[str, ...] = (
    "44RLU",  # IND 0-MW other control (shard 0, place 296) [EVALUATION-ONLY]
    "44PKC",  # IND 0-MW other control (shard 1, place 307) [EVALUATION-ONLY]
)
FIXED_PLUME_LOCKED_IND_TILES: tuple[str, ...] = (
    FIXED_PLUME_LOCKED_IND_EVAL_ONLY_PLANTS + FIXED_PLUME_LOCKED_IND_EVAL_ONLY_CONTROLS
)


def extract_subcells_from_tile_npz(
    npz_path: str,
    min_valid_frac: float = DEFAULT_MIN_VALID_FRAC,
    band_names: Sequence[str] | None = None,
) -> dict | None:
    """Extract 20x20 (5.5 km) sub-cell spectral features, signed S5P, and eval-only WRI MW.

    Invalid pixels (non-clear SCL or ANY L2A/L1C band <= 0 / nodata) are masked out
    jointly BEFORE averaging into 5.5 km sub-cells, and sub-cells with fewer than
    `min_valid_frac` (default 0.50 = 128/256) jointly valid pixels are dropped.
    """
    z = np.load(npz_path, allow_pickle=False)
    X_raw = z["X"]  # (T, C, H, W), uint16 reflectance * 10000
    T_len, n_bands, H, W = X_raw.shape
    if n_bands not in (15, 18) or H < 20 or W < 20:
        raise ValueError(f"Unexpected tile tensor shape {X_raw.shape} in {npz_path}")

    ny, nx = 20, 20
    by, bx = H // ny, W // nx
    Hc, Wc = ny * by, nx * bx

    X_f = X_raw[:, :, :Hc, :Wc].astype(np.float32) / 10000.0
    clear_px = np.isin(z["scl"][:, :Hc, :Wc], (4, 5, 6, 7)) if "scl" in z else np.ones((T_len, Hc, Wc), dtype=bool)
    l2_all_pos = np.all(X_f[:, :12, :, :] > 0.0, axis=1)
    l1_any_zero = np.any(X_f[:, 12:, :, :] <= 0.0, axis=1)
    n_l1_zero_on_valid_l2 = int((clear_px & l2_all_pos & l1_any_zero).sum())

    # Joint validity mask across clear SCL AND all bands (> 0, i.e., excludes nodata/0s)
    joint_valid = clear_px & np.all(X_f > 0.0, axis=1)

    X_blk = X_f.reshape(T_len, n_bands, ny, by, nx, bx)
    V_blk = joint_valid.reshape(T_len, ny, by, nx, bx)
    cnt = V_blk.sum(axis=(2, 4))  # (T, ny, nx)
    num = np.where(V_blk[:, None, :, :, :, :], X_blk, 0.0).sum(axis=(3, 5))
    cell_mean = np.where(cnt[:, None, :, :] > 0, num / np.maximum(cnt[:, None, :, :], 1), np.nan)
    valid_frac = V_blk.mean(axis=(2, 4))  # fraction of jointly valid 343m pixels per 5.5 km cell

    days = np.asarray(z["day"], dtype=np.int64)
    sun = np.nan_to_num(np.asarray(z["sun"], dtype=np.float32), nan=50.0) / 45.0 - 1.0
    sb = season_basis(days, k_harmonics=1).astype(np.float32)
    Y_raw = z["Y"].astype(np.float64) * S5P_SCALE[None, None, :, None, None]
    P_grid = z["P"].astype(np.float32) if "P" in z else np.zeros((ny, nx), dtype=np.float32)

    tile_name = os.path.basename(npz_path)
    if tile_name.startswith("w_") and tile_name.endswith(".npz"):
        tile_name = tile_name[2:-4]
    elif tile_name.endswith(".npz"):
        tile_name = tile_name[:-4]

    keep = (valid_frac >= min_valid_frac) & np.isfinite(cell_mean).all(axis=1)
    n_dropped_low_valid = int(((valid_frac > 0) & (valid_frac < min_valid_frac)).sum())
    t_idx, r_idx, c_idx = np.where(keep)
    if len(t_idx) == 0:
        return None

    spec_vals = cell_mean[t_idx, :, r_idx, c_idx].astype(np.float32)
    X_sub = np.column_stack([spec_vals, sb[t_idx], sun[t_idx, None]]).astype(np.float32)
    Y_sub = Y_raw[t_idx, :, :, r_idx, c_idx].astype(np.float32)
    scene_rank = np.asarray(z["scene_rank"], dtype=np.int16)[t_idx] if "scene_rank" in z else t_idx.astype(np.int16)
    if "curve_tier" in z:
        curve_tier = np.asarray(z["curve_tier"], dtype=np.int16)[t_idx]
    else:
        curve_tier = select_nested_curve_tiers(days)[t_idx]

    if band_names is not None:
        feat_names = list(band_names) + ["sin_doy", "cos_doy", "sun_elev"]
    elif n_bands == 15:
        feat_names = list(FEATURE_NAMES_S2_AUX)
    elif n_bands == 18:
        feat_names = list(FEATURE_NAMES_S2_18_AUX)
    else:
        feat_names = [str(b) for b in z["bands"]] + ["sin_doy", "cos_doy", "sun_elev"] if "bands" in z else []

    return {
        "X": X_sub,
        "Y": Y_sub,
        "countries": np.full(len(t_idx), str(z["country"]), dtype="<U8"),
        "tile_ids": np.full(len(t_idx), tile_name, dtype="<U24"),
        "lat": np.full(len(t_idx), float(z["lat"]), dtype=np.float64),
        "lon": np.full(len(t_idx), float(z["lon"]), dtype=np.float64),
        "days": days[t_idx],
        "scene_rank": scene_rank,
        "curve_tier": curve_tier,
        "cell_r": r_idx.astype(np.int16),
        "cell_c": c_idx.astype(np.int16),
        "eval_plant_mw": P_grid[r_idx, c_idx].astype(np.float32),
        "valid_frac": valid_frac[t_idx, r_idx, c_idx].astype(np.float32),
        "feature_names": feat_names,
        "_stats": {
            "n_l1_zero_on_valid_l2_px": n_l1_zero_on_valid_l2,
            "n_subcells_dropped_low_valid": n_dropped_low_valid,
            "n_subcells_kept": int(len(t_idx)),
        },
    }


def build_cache_bundle(
    tile_dir: str,
    out_dir: str,
    exclude_countries: Sequence[str] = (),
    min_valid_frac: float = DEFAULT_MIN_VALID_FRAC,
    max_plume_tiles: int = 8,
    allowed_plume_tiles: Sequence[str] | None = None,
    enforce_fixed_plume_list: bool = False,
) -> dict:
    """Pack raw `w_*.npz` tiles into fast cached sub-cell & pre-registered 343 m plume arrays."""
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(tile_dir, "w_*.npz")))
    excl = {str(c).upper() for c in exclude_countries}
    allow_set = {str(t).upper() for t in allowed_plume_tiles} if allowed_plume_tiles is not None else None

    sub_parts: list[dict] = []
    plume_tiles: dict[str, np.ndarray] = {}
    plume_tiles_saved: list[str] = []
    plume_count = 0
    clean_plume_count = 0
    kept_tiles: list[str] = []
    excluded_tiles: list[str] = []
    n_l1_zero_on_valid_l2_total = 0
    n_subcells_dropped_total = 0
    feat_names_ref: list[str] = list(FEATURE_NAMES_S2_AUX)

    for fpath in files:
        z = np.load(fpath, allow_pickle=False)
        ctry = str(z["country"]).upper()
        tname = os.path.basename(fpath)[2:-4]
        if ctry in excl:
            excluded_tiles.append(tname)
            continue

        sub = extract_subcells_from_tile_npz(fpath, min_valid_frac=min_valid_frac)
        if sub is not None:
            feat_names_ref = sub.pop("feature_names")
            st = sub.pop("_stats")
            n_l1_zero_on_valid_l2_total += st["n_l1_zero_on_valid_l2_px"]
            n_subcells_dropped_total += st["n_subcells_dropped_low_valid"]
            sub_parts.append(sub)
            kept_tiles.append(tname)

        p_sum = float(np.sum(z["P"])) if "P" in z else 0.0
        if allow_set is not None or enforce_fixed_plume_list:
            store_plume = (tname.upper() in (allow_set or set())) and (z["X"].shape[0] >= 4)
        else:
            want_plant = p_sum >= 500.0 and plume_count < max_plume_tiles and z["X"].shape[0] >= 4
            want_clean = p_sum < 10.0 and clean_plume_count < max_plume_tiles and z["X"].shape[0] >= 4
            store_plume = want_plant or want_clean
            if want_plant:
                plume_count += 1
            elif want_clean:
                clean_plume_count += 1

        if store_plume:
            plume_tiles[f"{tname}__X"] = z["X"]
            plume_tiles[f"{tname}__P"] = z["P"] if "P" in z else np.zeros((20, 20), dtype=np.float32)
            plume_tiles[f"{tname}__country"] = np.array([ctry], dtype="<U8")
            if "bands" in z:
                plume_tiles[f"{tname}__bands"] = z["bands"]
            plume_tiles_saved.append(tname)

    manifest = {
        "n_raw_files": len(files),
        "n_kept_tiles": len(kept_tiles),
        "n_excluded_tiles": len(excluded_tiles),
        "exclude_countries": sorted(excl),
        "min_valid_frac": float(min_valid_frac),
        "n_l1_zero_on_valid_l2_px": int(n_l1_zero_on_valid_l2_total),
        "n_subcells_dropped_low_valid": int(n_subcells_dropped_total),
        "allowed_plume_tiles": sorted(allow_set) if allow_set is not None else None,
        "plume_tiles_saved": plume_tiles_saved,
        "feature_names": feat_names_ref,
        "n_subcells": 0,
    }

    if sub_parts:
        sub_all = {k: np.concatenate([p[k] for p in sub_parts], axis=0) for k in sub_parts[0]}
        sub_all["feature_names"] = np.asarray(feat_names_ref, dtype="<U24")
        np.savez_compressed(os.path.join(out_dir, "subcells_5500m.npz"), **sub_all)
        manifest["n_subcells"] = int(len(sub_all["X"]))
        manifest["countries"] = sorted({str(c) for c in sub_all["countries"]})

    if plume_tiles:
        np.savez_compressed(os.path.join(out_dir, "plume_tiles_343m.npz"), **plume_tiles)

    with open(os.path.join(out_dir, "cache_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest
