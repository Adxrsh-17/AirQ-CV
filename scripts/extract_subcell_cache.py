#!/usr/bin/env python3
"""
Convert raw multi-country `w_*.npz` tiles into compact pre-processed Kaggle datasets:
  1. `subcells_5500m.npz` (+ `.parquet` when pyarrow/fastparquet exists):
     Every valid 20x20 (5.5 km) sub-cell across clear overpasses with 15 S2 L2A+L1C means,
     seasonal sin/cos, normalized sun elevation, signed 6-horizon S5P targets [0..120d],
     albedo proxy, country, and tile metadata.
  2. `plant_patches_343m.npz`:
     Multi-date 16x16 pixel patches at 343 m resolution for unsupervised temporal-flicker
     hard-example mining (`WRI P >= 500 MW` stored strictly for offline evaluation).
  3. `plume_tiles_343m.npz`:
     Compact full-tile 343 m stacks for `CMF_sat` plume control evaluation.
"""
from __future__ import annotations

import glob
import json
import os
from typing import Sequence
import numpy as np

from phase0.baselines import season_basis
from shortcuts.benchmark import FEATURE_NAMES_S2_AUX

S5P_SCALE = np.array([1e6, 1e6, 1e3], dtype=np.float64)


def extract_subcells_from_tile_npz(
    npz_path: str,
    min_valid_frac: float = 0.30,
) -> tuple[dict, dict | None]:
    """Extract 20x20 (5.5 km) sub-cell features and 16x16 (343 m) multi-date plant patches."""
    z = np.load(npz_path, allow_pickle=False)
    X_raw = z["X"]  # (T, 15, H, W), uint16 reflectance * 10000
    T_len, n_bands, H, W = X_raw.shape
    if n_bands != 15 or H < 20 or W < 20:
        raise ValueError(f"Unexpected tile tensor shape {X_raw.shape} in {npz_path}")

    ny, nx = 20, 20
    by, bx = H // ny, W // nx
    Hc, Wc = ny * by, nx * bx

    X_f = X_raw[:, :, :Hc, :Wc].astype(np.float32) / 10000.0
    if "scl" in z:
        scl = z["scl"][:, :Hc, :Wc]
        clear_px = np.isin(scl, (4, 5, 6, 7))
    else:
        clear_px = np.ones((T_len, Hc, Wc), dtype=bool)

    valid_px = clear_px[:, None, :, :] & (X_f > 0.0)
    # Shape: (T, 15, 20, by, 20, bx)
    X_blk = X_f.reshape(T_len, n_bands, ny, by, nx, bx)
    V_all = valid_px.reshape(T_len, n_bands, ny, by, nx, bx)

    cnt = V_all.sum(axis=(3, 5))  # (T, 15, 20, 20)
    num = np.where(V_all, X_blk, 0.0).sum(axis=(3, 5))
    cell_mean = np.where(cnt > 0, num / np.maximum(cnt, 1), np.nan)  # (T, 15, 20, 20)
    valid_frac = clear_px.reshape(T_len, ny, by, nx, bx).mean(axis=(2, 4))  # (T, 20, 20)

    days = np.asarray(z["day"], dtype=np.int64)
    sun = np.nan_to_num(np.asarray(z["sun"], dtype=np.float32), nan=50.0) / 45.0 - 1.0
    sb = season_basis(days, k_harmonics=1).astype(np.float32)  # (T, 2)

    Y_raw = z["Y"].astype(np.float64) * S5P_SCALE[None, None, :, None, None]  # (T, 6, 3, 20, 20)
    P_grid = z["P"].astype(np.float32) if "P" in z else np.zeros((ny, nx), dtype=np.float32)
    tile_name = os.path.basename(npz_path)
    if tile_name.startswith("w_") and tile_name.endswith(".npz"):
        tile_name = tile_name[2:-4]
    elif tile_name.endswith(".npz"):
        tile_name = tile_name[:-4]
    country = str(z["country"])
    lat = float(z["lat"])
    lon = float(z["lon"])

    # Keep valid 5.5 km sub-cells where cloud-free pixel fraction >= min_valid_frac and bands finite
    spec_ok = np.isfinite(cell_mean).all(axis=1)  # (T, 20, 20)
    keep = (valid_frac >= min_valid_frac) & spec_ok
    t_idx, r_idx, c_idx = np.where(keep)

    if len(t_idx) == 0:
        subcells = None
    else:
        spec_vals = cell_mean[t_idx, :, r_idx, c_idx].astype(np.float32)  # (N, 15)
        X_sub = np.column_stack([spec_vals, sb[t_idx], sun[t_idx, None]]).astype(np.float32)
        Y_sub = Y_raw[t_idx, :, :, r_idx, c_idx].astype(np.float32)  # (N, 6, 3)
        subcells = {
            "X": X_sub,
            "Y": Y_sub,
            "countries": np.full(len(t_idx), country, dtype="<U8"),
            "tile_ids": np.full(len(t_idx), tile_name, dtype="<U24"),
            "lat": np.full(len(t_idx), lat, dtype=np.float64),
            "lon": np.full(len(t_idx), lon, dtype=np.float64),
            "days": days[t_idx],
            "cell_r": r_idx.astype(np.int16),
            "cell_c": c_idx.astype(np.int16),
            "eval_plant_mw": P_grid[r_idx, c_idx].astype(np.float32),
            "valid_frac": valid_frac[t_idx, r_idx, c_idx].astype(np.float32),
        }

    # 343 m patch bundle: select plant cells (P>=500) + up to 24 background/glint cells per tile
    patch_dict = None
    if T_len >= 4 and by == 16 and bx == 16:
        pos_cells = np.argwhere(P_grid >= 500.0)
        bg_cells = np.argwhere(P_grid < 10.0)
        rng = np.random.default_rng(abs(hash(tile_name)) % (2**32))
        if len(bg_cells) > 24:
            sel = rng.choice(len(bg_cells), size=24, replace=False)
            bg_cells = bg_cells[sel]
        chosen = np.vstack([c for c in (pos_cells, bg_cells) if len(c) > 0])
        if len(chosen) > 0:
            # Advanced indexing on (2, 4) moves M to axis 0 -> (M, T, 15, 16, 16); swap to (T, M, 15, 16, 16)
            sel_v = V_all[:, :, chosen[:, 0], :, chosen[:, 1], :].swapaxes(0, 1)
            sel_x = X_blk[:, :, chosen[:, 0], :, chosen[:, 1], :].swapaxes(0, 1)
            patches = np.where(sel_v, sel_x, 0.0).reshape(-1, n_bands, 16, 16).astype(np.float16)
            m_cells = len(chosen)
            patch_dict = {
                "patches": patches,
                "tile_ids": np.full(T_len * m_cells, tile_name, dtype="<U24"),
                "countries": np.full(T_len * m_cells, country, dtype="<U8"),
                "days": np.repeat(days, m_cells),
                "date_idx": np.repeat(np.arange(T_len, dtype=np.int16), m_cells),
                "cell_r": np.tile(chosen[:, 0].astype(np.int16), T_len),
                "cell_c": np.tile(chosen[:, 1].astype(np.int16), T_len),
                "eval_plant_mw": np.tile(P_grid[chosen[:, 0], chosen[:, 1]].astype(np.float32), T_len),
            }

    return subcells, patch_dict


def build_pilot_cache_bundle(
    tile_dir: str,
    out_dir: str,
    exclude_countries: Sequence[str] = (),
    min_valid_frac: float = 0.30,
    max_plume_tiles: int = 8,
) -> dict:
    """Pack raw `w_*.npz` tiles into fast cached sub-cell & 343 m patch datasets."""
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(tile_dir, "w_*.npz")))
    excl = {str(c).upper() for c in exclude_countries}

    sub_parts: list[dict] = []
    patch_parts: list[dict] = []
    plume_tiles: dict[str, np.ndarray] = {}
    plume_count = 0
    clean_plume_count = 0
    kept_tiles: list[str] = []
    excluded_tiles: list[str] = []

    for fpath in files:
        z = np.load(fpath, allow_pickle=False)
        ctry = str(z["country"]).upper()
        tname = os.path.basename(fpath)[2:-4]
        if ctry in excl:
            excluded_tiles.append(tname)
            continue

        sub, patch = extract_subcells_from_tile_npz(fpath, min_valid_frac=min_valid_frac)
        if sub is not None:
            sub_parts.append(sub)
            kept_tiles.append(tname)
        if patch is not None:
            patch_parts.append(patch)

        # Save limited 343 m full-scene tiles (plant + clean) for CMF_sat evaluation
        p_sum = float(np.sum(z["P"])) if "P" in z else 0.0
        want_plant = p_sum >= 500.0 and plume_count < max_plume_tiles and z["X"].shape[0] >= 4
        want_clean = p_sum < 10.0 and clean_plume_count < max_plume_tiles and z["X"].shape[0] >= 4
        if want_plant or want_clean:
            plume_tiles[f"{tname}__X"] = z["X"]
            plume_tiles[f"{tname}__P"] = z["P"] if "P" in z else np.zeros((20, 20), dtype=np.float32)
            plume_tiles[f"{tname}__country"] = np.array([ctry], dtype="<U8")
            if want_plant:
                plume_count += 1
            else:
                clean_plume_count += 1

    manifest = {
        "n_raw_files": len(files),
        "n_kept_tiles": len(kept_tiles),
        "n_excluded_tiles": len(excluded_tiles),
        "exclude_countries": sorted(excl),
        "feature_names": list(FEATURE_NAMES_S2_AUX),
        "n_subcells": 0,
        "n_plant_patches_343m": 0,
    }

    if sub_parts:
        sub_all = {k: np.concatenate([p[k] for p in sub_parts], axis=0) for k in sub_parts[0]}
        sub_all["feature_names"] = np.asarray(FEATURE_NAMES_S2_AUX, dtype="<U16")
        sub_npz = os.path.join(out_dir, "subcells_5500m.npz")
        np.savez_compressed(sub_npz, **sub_all)
        manifest["n_subcells"] = int(len(sub_all["X"]))
        manifest["countries"] = sorted({str(c) for c in sub_all["countries"]})

        # Write compact parquet alongside .npz when pandas/pyarrow exist
        try:
            import pandas as pd

            df_dict = {nm: sub_all["X"][:, i] for i, nm in enumerate(FEATURE_NAMES_S2_AUX)}
            df_dict["country"] = sub_all["countries"]
            df_dict["tile_id"] = sub_all["tile_ids"]
            df_dict["lat"] = sub_all["lat"]
            df_dict["lon"] = sub_all["lon"]
            df_dict["day"] = sub_all["days"]
            df_dict["cell_r"] = sub_all["cell_r"]
            df_dict["cell_c"] = sub_all["cell_c"]
            df_dict["eval_plant_mw"] = sub_all["eval_plant_mw"]
            df_dict["valid_frac"] = sub_all["valid_frac"]
            for gi, gn in enumerate(("NO2", "SO2", "CO")):
                for hi, hd in enumerate((0, 5, 15, 30, 60, 120)):
                    df_dict[f"y_{gn}_d{hd}"] = sub_all["Y"][:, hi, gi]
            df = pd.DataFrame(df_dict)
            pq_path = os.path.join(out_dir, "subcells_5500m.parquet")
            df.to_parquet(pq_path, index=False)
        except Exception:
            pass

    if patch_parts:
        p_all = {k: np.concatenate([p[k] for p in patch_parts], axis=0) for k in patch_parts[0]}
        np.savez_compressed(os.path.join(out_dir, "plant_patches_343m.npz"), **p_all)
        manifest["n_plant_patches_343m"] = int(len(p_all["patches"]))

    if plume_tiles:
        np.savez_compressed(os.path.join(out_dir, "plume_tiles_343m.npz"), **plume_tiles)

    with open(os.path.join(out_dir, "cache_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build pre-processed 5.5 km sub-cell + 343 m patch cache from w_*.npz tiles.")
    ap.add_argument("--tile-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--exclude-countries", nargs="*", default=[])
    ap.add_argument("--min-valid-frac", type=float, default=0.30)
    args = ap.parse_args()
    res = build_pilot_cache_bundle(
        args.tile_dir,
        args.out_dir,
        exclude_countries=args.exclude_countries,
        min_valid_frac=args.min_valid_frac,
    )
    print(json.dumps(res, indent=2))
