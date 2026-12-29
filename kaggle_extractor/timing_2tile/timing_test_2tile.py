#!/usr/bin/env python3
"""
One-shot 2-Tile, 60-Date, 18-Band Kaggle CPU Timing & Data-Integrity Test.

Tiles:
  1. `SAU_Riyadh` (non-test dev tile, 24.950, 47.065)
  2. `TN_Neyveli` (11.570, 79.450 — FOR TIMING & DATA-INTEGRITY CHECKS ONLY)

Measures exact wall time per stage (STAC search, L1C index, S2 18-band download,
S5P 6-lead labeling, npz save), clear scene counts, file sizes, failed downloads,
L1C/L2A stats per band 0..17, and S5P target variances/units.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

REPO_URL = "https://github.com/Adxrsh-17/AirQ-CV.git"
BRANCH = os.environ.get("AIRQ_BRANCH", "fix/scientific-contracts-and-extraction-plan")
WORKDIR = "/tmp/AirQ-CV"

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pyyaml", "rasterio", "pyproj"])
if os.path.isdir(WORKDIR):
    subprocess.check_call(["git", "-C", WORKDIR, "fetch", "origin", "--prune"])
else:
    subprocess.check_call(["git", "clone", REPO_URL, WORKDIR])
subprocess.check_call(["git", "-C", WORKDIR, "checkout", BRANCH])
subprocess.check_call(["git", "-C", WORKDIR, "reset", "--hard", f"origin/{BRANCH}"])
if WORKDIR not in sys.path:
    sys.path.insert(0, WORKDIR)

import numpy as np
from rasterio.transform import from_origin
from rasterio.warp import transform

from scripts.extract_subcell_cache import build_cache_bundle

s2_src = open(os.path.join(WORKDIR, "LandUse", "scripts", "s2_bands13_extract.py"), encoding="utf-8").read().split('if __name__ == "__main__"')[0]
world_src = open(os.path.join(WORKDIR, "LandUse", "scripts", "world_extract.py"), encoding="utf-8").read().split('if __name__ == "__main__"')[0]
ns: dict = {"USE_18_BANDS": True, "WITH_MODIS": False}
exec(compile(s2_src + "\n" + world_src, "world_extract_combined.py", "exec"), ns)

os.environ.update(ns["ENV"])
_, th = ns["places"](seed=0)

TEST_TILES = [
    (101, "plant_timing", "SAU", 24.950, 47.065),
    (0, "TN_timing_integrity_only", "IND", 11.570, 79.450),
]

out_dir = "/kaggle/working/timing_2tile" if os.path.isdir("/kaggle/working") else os.path.join(WORKDIR, "runs", "timing_2tile")
raw_dir = os.path.join(out_dir, "world_tiles")
os.makedirs(raw_dir, exist_ok=True)

L1_NAMES = {k for k, _ in ns["L1_BANDS_ALL"]}
wb_cols = ns["WB18"]
WG = ns["WG"]
GN = list(WG)
NC = ns["NC"]
LEADS = ns["LEADS"]

tile_reports = []
t_global0 = time.time()

for seed_n, kind, country, lat0, lon0 in TEST_TILES:
    rep: dict = {"kind": kind, "country": country, "seed_lat": lat0, "seed_lon": lon0}
    t0 = time.time()
    tile, its = ns["pick_scenes"](lat0, lon0, 60, seed_n)
    t_stac = time.time()
    rep["tile"] = tile
    rep["stac_search_sec"] = round(t_stac - t0, 2)
    rep["n_stac_scenes_lt20cloud"] = len(its)

    cand_map = ns["l1c_index_candidates"](tile)
    matched_pairs = []
    for it_obj in its:
        m_l1 = ns["match_l1c_product"](cand_map, it_obj)
        if m_l1 is not None:
            matched_pairs.append((it_obj, m_l1))
    t_l1c = time.time()
    rep["l1c_index_sec"] = round(t_l1c - t_stac, 2)
    rep["n_l1c_matched_scenes"] = len(matched_pairs)

    s2_errors = []

    def _one_s2(pair):
        it_obj, m_l1 = pair
        try:
            return ns["world_scene"](it_obj, m_l1, use_18_bands=True)
        except Exception as e:
            s2_errors.append(f"{it_obj['day']}: {repr(e)[:120]}")
            return None

    with ThreadPoolExecutor(5) as ex:
        R_raw = list(ex.map(_one_s2, matched_pairs))
    ok = [
        k
        for k, r in enumerate(R_raw)
        if r is not None and (np.isin(r[1], (4, 5, 6, 7)) & np.all(r[0] > 0, axis=0)).mean() > 0.35
    ]
    its_ok = [matched_pairs[k][0] for k in ok]
    R = [R_raw[k] for k in ok]
    t_s2 = time.time()
    rep["s2_18band_download_sec"] = round(t_s2 - t_l1c, 2)
    rep["n_readable_scenes"] = sum(1 for r in R_raw if r is not None)
    rep["n_clear_scenes_kept"] = len(R)
    rep["n_failed_s2_downloads"] = len(s2_errors)
    rep["s2_errors_sample"] = s2_errors[:5]

    if len(R) < 4:
        rep["status"] = "insufficient_clear_scenes"
        tile_reports.append(rep)
        continue

    tr, crs = R[0][2], R[0][3]
    x0, y0 = tr.c, tr.f
    dst = from_origin(x0, y0, 109800 / NC, 109800 / NC)
    (lon,), (lat,) = transform(crs, "EPSG:4326", [x0 + 54900], [y0 - 54900])

    jobs = [
        (k, a, g, dt.datetime.strptime(i["day"], "%Y%m%d").date() + dt.timedelta(days=l + o))
        for k, i in enumerate(its_ok)
        for a, l in enumerate(LEADS)
        for o in ((0,) if l == 0 else (-2, -1, 0, 1, 2))
        for g in range(3)
    ]
    s5_errors = []
    with ThreadPoolExecutor(6) as ex:
        list(
            ex.map(
                lambda pd_: ns["s5_keys"](*pd_),
                {
                    (p, d + dt.timedelta(days=o))
                    for _, _, g, d in jobs
                    for p in [list(WG.values())[g][0]]
                    for o in {
                        ((dt.datetime(d.year, d.month, d.day) + dt.timedelta(hours=13.5 - lon / 15 - 0.85 + h)).date() - d).days
                        for h in (-1.7, 1.7)
                    }
                },
            )
        )
    S = np.zeros((len(its_ok), 6, 3, NC, NC))
    C = np.zeros_like(S)

    def _lab(j):
        try:
            return ns["s5_tile"](GN[j[2]], j[3], lat, lon, dst, crs)
        except Exception as e:
            s5_errors.append(f"{GN[j[2]]}/{j[3]}: {repr(e)[:120]}")
            return None

    with ThreadPoolExecutor(28) as ex:
        for j, z in zip(jobs, ex.map(_lab, jobs)):
            if z is not None:
                f = np.isfinite(z)
                S[j[0], j[1], j[2]][f] += z[f]
                C[j[0], j[1], j[2]][f] += 1
    t_s5 = time.time()
    rep["s5p_label_sec"] = round(t_s5 - t_s2, 2)
    rep["n_s5p_jobs"] = len(jobs)
    rep["n_failed_s5p_downloads"] = len(s5_errors)
    rep["s5p_errors_sample"] = s5_errors[:5]

    P = np.zeros((NC, NC), np.float32)
    near = th[(np.abs(th.latitude - lat) < 1) & (np.abs(th.longitude - lon) < 2)]
    if len(near):
        px, py = transform("EPSG:4326", crs, near.longitude.tolist(), near.latitude.tolist())
        for a, b, mw in zip(px, py, near.capacity_mw):
            c_idx, r_idx = int((a - x0) // 5490), int((y0 - b) // 5490)
            if 0 <= r_idx < NC and 0 <= c_idx < NC:
                P[r_idx, c_idx] += mw

    X_stack = np.stack([r[0] for r in R])
    scl_stack = np.stack([r[1] for r in R])
    Y_arr = np.where(C > 0, S / np.maximum(C, 1), np.nan).astype(np.float32)
    day_arr = np.array([int(i["day"]) for i in its_ok])
    tier_arr = ns["_nested_curve_tiers"](day_arr)

    npz_path = os.path.join(raw_dir, f"w_{tile}.npz")
    np.savez_compressed(
        npz_path,
        X=X_stack,
        scl=scl_stack,
        Y=Y_arr,
        n=C.astype(np.uint8),
        E=np.empty((0,), np.float16),
        P=P,
        day=day_arr,
        curve_tier=tier_arr,
        sun=np.array([i["sun"] or np.nan for i in its_ok], np.float32),
        lat=lat,
        lon=lon,
        kind=kind,
        country=country,
        bands=wb_cols,
        leads=LEADS,
    )
    t_save = time.time()
    rep["save_npz_sec"] = round(t_save - t_s5, 2)
    rep["total_tile_sec"] = round(t_save - t0, 2)
    rep["w_npz_bytes"] = os.path.getsize(npz_path)
    rep["w_npz_mb"] = round(rep["w_npz_bytes"] / (1024 * 1024), 2)
    rep["nested_tier_counts"] = {
        "le_10": int((tier_arr <= 10).sum()),
        "le_30": int((tier_arr <= 30).sum()),
        "le_60": int((tier_arr <= 60).sum()),
    }

    band_table = []
    for bi, bname in enumerate(wb_cols):
        vals = X_stack[:, bi, :, :]
        pos = vals[vals > 0]
        band_table.append(
            {
                "idx": bi,
                "band": bname,
                "product_level": "L1C" if bname in L1_NAMES else "L2A",
                "nonzero_frac": round(float((vals > 0).mean()), 4),
                "median_dn": float(np.median(pos)) if len(pos) else None,
            }
        )
    rep["band_audit"] = band_table

    l2_all_pos = np.all(X_stack[:, :12, :, :] > 0, axis=1)
    l1_any_zero = np.any(X_stack[:, 12:, :, :] <= 0, axis=1)
    scl_clear = np.isin(scl_stack, (4, 5, 6, 7))
    rep["l1c_zero_where_l2a_valid"] = {
        "all_pixels_count": int((l2_all_pos & l1_any_zero).sum()),
        "all_pixels_frac": round(float((l2_all_pos & l1_any_zero).mean()), 6),
        "clear_pixels_count": int((scl_clear & l2_all_pos & l1_any_zero).sum()),
        "clear_pixels_frac": round(float((scl_clear & l2_all_pos & l1_any_zero).mean()), 6),
    }

    gas_stats = {}
    scale_map = {"NO2": ("umol/m2", 1e6), "SO2": ("umol/m2", 1e6), "CO": ("mmol/m2", 1e3)}
    for gi, gn in enumerate(GN):
        unit, sc = scale_map[gn]
        y0_raw = Y_arr[:, 0, gi]
        ok_y = np.isfinite(y0_raw)
        ys_scaled = y0_raw[ok_y] * sc
        gas_stats[gn] = {
            "unit_si": "mol/m2",
            "unit_scaled": unit,
            "valid_frac_all_leads": round(float(np.isfinite(Y_arr[:, :, gi]).mean()), 4),
            "neg_frac_lead0": round(float((y0_raw[ok_y] < 0).mean()), 4) if ok_y.any() else None,
            "var_si": float(np.var(y0_raw[ok_y], ddof=1)) if ok_y.sum() >= 2 else None,
            "var_scaled": float(np.var(ys_scaled, ddof=1)) if ok_y.sum() >= 2 else None,
        }
    rep["gas_stats"] = gas_stats
    tile_reports.append(rep)

t_pack0 = time.time()
manifest = build_cache_bundle(tile_dir=raw_dir, out_dir=out_dir, exclude_countries=(), min_valid_frac=0.50)
t_pack1 = time.time()

# Verify that a resumed shard can read previously saved w_*.npz & state from a previous run directory
from scripts.shard_extractor import get_shard_place_indices, run_shard_extraction

pl_world, th_world = ns["places"](seed=0)
prev_run_dir = os.path.join(out_dir, "prev_ind_run")
resume_check_dir = os.path.join(out_dir, "resume_verify_shard")
os.makedirs(os.path.join(prev_run_dir, "world_tiles"), exist_ok=True)
import shutil
shutil.copy2(os.path.join(raw_dir, "w_44PLT.npz"), os.path.join(prev_run_dir, "world_tiles", "w_44PLT.npz"))
with open(os.path.join(prev_run_dir, "shard_state_0.json"), "w", encoding="utf-8") as f:
    json.dump({"completed_places": [0], "permanent_skips": [], "completed_tiles": ["44PLT"], "runs": 1}, f)

probe_calls = []
def _probe_tile(job):
    probe_calls.append(int(job[0]))
    return int(job[0]), "time limit"

ind0_places = get_shard_place_indices(pl_world, mode="locked_ind", shard=0, shards=4)
resume_manifest = run_shard_extraction(
    mode="locked_ind",
    shard=0,
    shards=4,
    pl=pl_world,
    th=th_world,
    world_tile_fn=_probe_tile,
    out_root=resume_check_dir,
    max_hours=0.01,
    max_workers=1,
    min_valid_frac=0.50,
    resume_dirs=(prev_run_dir,),
)
resume_verification = {
    "target_shard": "locked_ind_0",
    "place_0_in_shard": int(ind0_places[0]),
    "place_0_skipped_without_call": (0 not in probe_calls),
    "skipped_on_resume": int(resume_manifest["skipped_on_resume"]),
    "loaded_prev_tiles": int(resume_manifest["n_kept_tiles"]),
    "loaded_subcells": int(resume_manifest["n_subcells"]),
    "saved_plume_tiles": resume_manifest["plume_tiles_saved"],
}

sub_path = os.path.join(out_dir, "subcells_5500m.npz")
plume_path = os.path.join(out_dir, "plume_tiles_343m.npz")
final = {
    "total_wall_sec": round(time.time() - t_global0, 2),
    "pack_cache_sec": round(t_pack1 - t_pack0, 2),
    "packed_sizes_mb": {
        "subcells_5500m_npz": round(os.path.getsize(sub_path) / (1024 * 1024), 2) if os.path.isfile(sub_path) else 0.0,
        "plume_tiles_343m_npz": round(os.path.getsize(plume_path) / (1024 * 1024), 2) if os.path.isfile(plume_path) else 0.0,
    },
    "manifest": manifest,
    "resume_verification": resume_verification,
    "tiles": tile_reports,
}

rep_path = "/kaggle/working/timing_2tile_report.json" if os.path.isdir("/kaggle/working") else os.path.join(out_dir, "timing_2tile_report.json")
with open(rep_path, "w", encoding="utf-8") as f:
    json.dump(final, f, indent=2)
print(json.dumps(final, indent=2), flush=True)
