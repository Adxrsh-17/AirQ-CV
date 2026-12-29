#!/usr/bin/env python3
"""
Strict CPU Shard Merge & Verification Utility (`scripts/merge_shards.py`).

Merges finished Kaggle shard directories into clean, audit-verified bundles while:
  1. Enforcing identical git commit SHA across all merged shards (`run_provenance.json`).
  2. Rejecting duplicate tiles across shards and missing/incomplete shard outputs.
  3. Rejecting duplicate dates within any tile (`w_*.npz` & subcell rows) and verifying nested tiers.
  4. Enforcing identical spectral band order (`WB18`), feature names, lead horizons, and S5P units
     (signed SO2 preserved; zero MODIS columns in main merge).
  5. Keeping pilot shards (`IND` forbidden) and locked India shards (`IND`-only) strictly separate.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Any, Sequence
import numpy as np

from scripts.extract_subcell_cache import (
    DEFAULT_MIN_VALID_FRAC,
    FIXED_PLUME_LOCKED_IND_TILES,
    FIXED_PLUME_PILOT_TILES,
    build_cache_bundle,
)

EXPECTED_BANDS_18 = (
    "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12",
    "T1", "T9", "T10", "T2", "T3", "T4",
)
EXPECTED_FEATURES_21 = EXPECTED_BANDS_18 + ("sin_doy", "cos_doy", "sun_elev")
EXPECTED_LEADS = (0, 5, 15, 30, 60, 120)
EXPECTED_UNITS = {"NO2": "umol/m2", "SO2": "umol/m2", "CO": "mmol/m2"}


def _load_json(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _find_shard_dirs(input_roots: Sequence[str], mode: str) -> list[str]:
    """Locate individual shard directories containing `shard_state_*.json` or `world_tiles/`."""
    found: list[str] = []
    seen_abs: set[str] = set()
    for root in input_roots:
        if not root or not os.path.isdir(root):
            continue
        for pat in ("shard_state_*.json", "cache_manifest.json"):
            for fp in sorted(glob.glob(os.path.join(root, "**", pat), recursive=True)):
                d = os.path.abspath(os.path.dirname(fp))
                if d in seen_abs:
                    continue
                # Inspect mode if recorded
                data = _load_json(fp)
                rec_mode = data.get("mode")
                if rec_mode is not None and rec_mode != mode:
                    continue
                if os.path.isdir(os.path.join(d, "world_tiles")):
                    seen_abs.add(d)
                    found.append(d)
    return sorted(found)


def validate_and_merge_shards(
    shard_dirs: Sequence[str],
    out_dir: str,
    mode: str,
    expected_commit: str | None = None,
    expected_n_shards: int | None = None,
    allow_incomplete_shards: bool = False,
    min_valid_frac: float = DEFAULT_MIN_VALID_FRAC,
) -> dict[str, Any]:
    """
    Validate shard provenance, completeness, tile/date uniqueness, band order, units,
    and country isolation before merging raw `w_*.npz` tiles into a unified cache bundle.
    """
    if mode not in ("pilot", "locked_ind"):
        raise ValueError(f"mode must be 'pilot' or 'locked_ind', got {mode!r}")
    if not shard_dirs:
        raise ValueError(f"No {mode} shard directories provided.")

    commits: set[str] = set()
    shard_indices_seen: set[int] = set()
    tile_to_shards: dict[str, list[str]] = {}
    all_raw_files: list[str] = []
    tile_date_counts: dict[str, int] = {}
    missing_place_indices: list[int] = []

    for sdir in shard_dirs:
        # 1. Commit provenance check
        prov_paths = sorted(glob.glob(os.path.join(sdir, "*run_provenance*.json")))
        if not prov_paths:
            raise ValueError(f"Missing run_provenance.json in shard directory {sdir}")
        prov = _load_json(prov_paths[0])
        commit = str(prov.get("commit", "")).strip()
        if not commit:
            raise ValueError(f"Empty commit SHA in provenance of {sdir}")
        if expected_commit and not commit.startswith(expected_commit) and not expected_commit.startswith(commit):
            raise ValueError(f"Commit mismatch in {sdir}: expected {expected_commit}, got {commit}")
        commits.add(commit)
        if prov.get("mode") and prov["mode"] != mode:
            raise ValueError(f"Shard {sdir} has mode={prov['mode']!r}, expected {mode!r}")
        if "shard_idx" in prov:
            idx_val = int(prov["shard_idx"])
            if idx_val in shard_indices_seen:
                raise ValueError(f"Duplicate shard_idx={idx_val} across shard directories")
            shard_indices_seen.add(idx_val)

        # Band order check on provenance & cache_manifest
        b_list = tuple(str(b) for b in prov.get("band_list", ()))
        if b_list and b_list != EXPECTED_BANDS_18:
            raise ValueError(f"Band order mismatch in {sdir} provenance: {b_list} != {EXPECTED_BANDS_18}")
        f_list = tuple(str(f) for f in prov.get("feature_names", ()))
        if f_list and f_list != EXPECTED_FEATURES_21:
            raise ValueError(f"Feature list mismatch in {sdir} provenance: {f_list} != {EXPECTED_FEATURES_21}")

        cm_path = os.path.join(sdir, "cache_manifest.json")
        if os.path.isfile(cm_path):
            cm = _load_json(cm_path)
            cm_feats = tuple(str(f) for f in cm.get("feature_names", ()))
            if cm_feats and cm_feats != EXPECTED_FEATURES_21:
                raise ValueError(f"cache_manifest feature mismatch in {sdir}: {cm_feats}")

        # 2. Shard completeness check
        state_paths = sorted(glob.glob(os.path.join(sdir, "shard_state_*.json")))
        if state_paths:
            st = _load_json(state_paths[0])
            targets = set(int(x) for x in st.get("target_place_indices", []))
            done_p = set(int(x) for x in st.get("completed_places", []))
            perm_p = set(int(x) for x in st.get("permanent_skips", []))
            unhandled = sorted(targets - done_p - perm_p)
            if unhandled or st.get("paused_for_budget"):
                missing_place_indices.extend(unhandled)
                if not allow_incomplete_shards:
                    raise ValueError(
                        f"Incomplete shard {sdir}: paused={st.get('paused_for_budget')}, missing places={unhandled}"
                    )

        # 3. Raw tile checks (no duplicates across shards, no duplicate dates, band/lead/country checks)
        raw_files = sorted(glob.glob(os.path.join(sdir, "world_tiles", "w_*.npz")))
        for fp in raw_files:
            tname = os.path.basename(fp)[2:-4]
            tile_to_shards.setdefault(tname, []).append(sdir)
            if len(tile_to_shards[tname]) > 1:
                raise ValueError(f"Duplicate tile {tname} found across shards: {tile_to_shards[tname]}")

            z = np.load(fp, allow_pickle=False)
            ctry = str(z["country"]).upper()
            if mode == "pilot" and ctry == "IND":
                raise ValueError(f"Locked IND tile {tname} found inside pilot shard {sdir}!")
            if mode == "locked_ind" and ctry != "IND":
                raise ValueError(f"Non-IND tile {tname} ({ctry}) found inside locked_ind shard {sdir}!")

            if "bands" in z:
                z_bands = tuple(str(b) for b in z["bands"].tolist())
                if z_bands != EXPECTED_BANDS_18:
                    raise ValueError(f"Band order mismatch in {fp}: {z_bands} != {EXPECTED_BANDS_18}")
            if "leads" in z:
                z_leads = tuple(int(l) for l in z["leads"].tolist())
                if z_leads != EXPECTED_LEADS:
                    raise ValueError(f"Leads mismatch in {fp}: {z_leads} != {EXPECTED_LEADS}")
            if "E" in z and z["E"].size > 0:
                raise ValueError(f"MODIS channels must remain excluded in main extraction, found E shape {z['E'].shape} in {fp}")

            days = np.asarray(z["day"], dtype=np.int64)
            if len(days) != len(np.unique(days)):
                raise ValueError(f"Duplicate acquisition dates detected in {fp}")
            if "curve_tier" in z:
                tiers = set(int(t) for t in np.unique(z["curve_tier"]).tolist())
                if not tiers.issubset({10, 30, 60}):
                    raise ValueError(f"Unexpected curve_tier values {tiers} in {fp}")
            if z["X"].shape[1] != 18:
                raise ValueError(f"Expected 18 bands in {fp}, got shape {z['X'].shape}")

            # Verify raw Y SI scale sanity (CO typically ~0.01-0.10 mol/m2, NOT scaled *1e3 yet)
            if "Y" in z and np.isfinite(z["Y"][:, :, 2]).any():
                co_med = float(np.nanmedian(z["Y"][:, :, 2]))
                if not (0.0 <= co_med <= 1.0):
                    raise ValueError(f"Unexpected CO SI column median {co_med} mol/m2 in {fp}; unit mismatch suspected")

            tile_date_counts[tname] = int(len(days))
            all_raw_files.append(fp)

    if len(commits) != 1:
        raise ValueError(f"Multiple commits found across shards: {sorted(commits)}")
    if expected_n_shards is not None and len(shard_indices_seen) != int(expected_n_shards):
        if not allow_incomplete_shards:
            raise ValueError(
                f"Missing shards for mode={mode}: expected {expected_n_shards}, got indices {sorted(shard_indices_seen)}"
            )

    # Stage links/copies of validated raw tiles into out_dir/world_tiles and build isolated cache bundle
    os.makedirs(out_dir, exist_ok=True)
    merged_raw = os.path.join(out_dir, "world_tiles")
    os.makedirs(merged_raw, exist_ok=True)
    for fp in all_raw_files:
        dst = os.path.join(merged_raw, os.path.basename(fp))
        if not os.path.exists(dst):
            try:
                os.link(fp, dst)
            except OSError:
                import shutil
                shutil.copy2(fp, dst)

    excl = ("IND",) if mode == "pilot" else ()
    fixed_plume = FIXED_PLUME_PILOT_TILES if mode == "pilot" else FIXED_PLUME_LOCKED_IND_TILES
    manifest = build_cache_bundle(
        tile_dir=merged_raw,
        out_dir=out_dir,
        exclude_countries=excl,
        min_valid_frac=min_valid_frac,
        allowed_plume_tiles=fixed_plume,
        enforce_fixed_plume_list=True,
    )

    # Final check on packed subcells: zero duplicate (tile_id, day, cell_r, cell_c) keys + S5P unit metadata
    sub_path = os.path.join(out_dir, "subcells_5500m.npz")
    if os.path.isfile(sub_path):
        sub = np.load(sub_path, allow_pickle=False)
        keys = set(
            zip(
                sub["tile_ids"].tolist(),
                sub["days"].tolist(),
                sub["cell_r"].tolist(),
                sub["cell_c"].tolist(),
            )
        )
        if len(keys) != len(sub["X"]):
            raise ValueError(f"Duplicate sub-cell keys detected in {sub_path}: unique={len(keys)} vs total={len(sub['X'])}")
        # Confirm SI->display scaling occurred cleanly (~CO median ~32 mmol/m2, not ~0.032)
        co_sub = sub["Y"][:, 0, 2]
        if np.isfinite(co_sub).any():
            co_sub_med = float(np.nanmedian(co_sub))
            if not (1.0 <= co_sub_med <= 200.0):
                raise ValueError(f"Packed CO median {co_sub_med} outside expected mmol/m2 range [1, 200]")

    merge_report = {
        "mode": mode,
        "commit": next(iter(commits)),
        "shard_indices_merged": sorted(shard_indices_seen),
        "n_shards_merged": len(shard_dirs),
        "n_tiles_merged": len(all_raw_files),
        "missing_place_indices": missing_place_indices,
        "units": EXPECTED_UNITS,
        "bands_18": list(EXPECTED_BANDS_18),
        "leads_days": list(EXPECTED_LEADS),
        "tile_date_counts": tile_date_counts,
        "cache_manifest": manifest,
    }
    with open(os.path.join(out_dir, "merge_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(merge_report, f, indent=2)
    return merge_report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Merge and verify AirQ-CV extraction shards separately for pilot vs locked IND.")
    ap.add_argument("--mode", required=True, choices=["pilot", "locked_ind"])
    ap.add_argument("--input-root", action="append", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--expected-commit", default=None)
    ap.add_argument("--expected-n-shards", type=int, default=None)
    ap.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args(argv)

    sdirs = _find_shard_dirs(args.input_root, mode=args.mode)
    rep = validate_and_merge_shards(
        sdirs,
        out_dir=args.out_dir,
        mode=args.mode,
        expected_commit=args.expected_commit,
        expected_n_shards=args.expected_n_shards,
        allow_incomplete_shards=args.allow_incomplete,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
