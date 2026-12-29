"""Tests verifying 18-band L1C/L2A extraction, nested 10/30/60 subsets, fixed val/test countries, and make_world compilation."""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np

from phase0.splits import (
    FIXED_LOCKED_TEST_COUNTRIES,
    FIXED_UNSEEN_TEST_COUNTRIES,
    FIXED_VAL_COUNTRIES,
    build_split_assignments,
    select_nested_curve_tiers,
    validate_strict_locked_splits,
)
from scripts.extract_subcell_cache import build_cache_bundle, extract_subcells_from_tile_npz
from scripts.kaggle_train_eval import load_decoupled_cache
from shortcuts.benchmark import FEATURE_NAMES_S2_18_AUX


def _write_18band_tile(path: str, country: str, lat: float, lon: float, n_dates: int = 60) -> None:
    rng = np.random.default_rng(abs(hash(country)) % (2**32))
    X = rng.integers(500, 4000, size=(n_dates, 18, 40, 40), dtype=np.uint16)
    scl = np.full((n_dates, 40, 40), 4, dtype=np.uint8)
    Y = rng.normal(0.0, 2e-5, size=(n_dates, 6, 3, 20, 20)).astype(np.float32)
    P = np.zeros((20, 20), dtype=np.float32)
    # Valid calendar dates across 2020..2025 (including 2025 forward window for locked IND)
    days = []
    for i in range(n_dates):
        y = 2020 + (i // 10)
        m = 1 + (i % 10)
        days.append(y * 10000 + m * 100 + 15)
    days_arr = np.array(days, dtype=np.int64)
    tiers = select_nested_curve_tiers(days_arr)
    np.savez(
        path,
        X=X,
        scl=scl,
        Y=Y,
        P=P,
        day=days_arr,
        curve_tier=tiers,
        sun=np.full(n_dates, 52.0, dtype=np.float32),
        lat=np.float64(lat),
        lon=np.float64(lon),
        country=np.array(country),
        bands=np.array(FEATURE_NAMES_S2_18_AUX[:18]),
    )


def test_nested_10_30_60_subsets_and_18band_features():
    days = [20200101 + (i // 12) * 10000 + (i % 12) * 100 for i in range(60)]
    tiers = select_nested_curve_tiers(days)
    m10 = tiers <= 10
    m30 = tiers <= 30
    m60 = tiers <= 60
    assert int(m10.sum()) == 10
    assert int(m30.sum()) == 30
    assert int(m60.sum()) == 60
    assert np.all(m30[m10]) and np.all(m60[m30])


def test_18band_cache_and_fixed_val_test_countries_across_all_three_sizes(tmp_path):
    dev_raw = tmp_path / "dev_raw"
    dev_out = tmp_path / "dev_cache"
    ind_raw = tmp_path / "ind_raw"
    ind_out = tmp_path / "ind_cache"
    for p in (dev_raw, ind_raw):
        p.mkdir()

    # Non-IND dev tiles: USA & SAU in train (spanning 2020..2025 for forward_test),
    # ITA & MAR in fixed validation, AUS & KOR in fixed unseen test countries
    _write_18band_tile(str(dev_raw / "w_TUSA01.npz"), "USA", 33.0, -83.8, n_dates=60)
    _write_18band_tile(str(dev_raw / "w_TSAU01.npz"), "SAU", 24.9, 47.0, n_dates=60)
    _write_18band_tile(str(dev_raw / "w_TITA01.npz"), "ITA", 41.9, 12.5, n_dates=60)
    _write_18band_tile(str(dev_raw / "w_TMAR01.npz"), "MAR", 33.5, -7.6, n_dates=60)
    _write_18band_tile(str(dev_raw / "w_TAUS01.npz"), "AUS", -33.8, 151.2, n_dates=60)
    _write_18band_tile(str(dev_raw / "w_TKOR01.npz"), "KOR", 36.5, 127.5, n_dates=60)
    # Separately extracted locked IND/TN tile
    _write_18band_tile(str(ind_raw / "w_T44PLV.npz"), "IND", 11.57, 79.45, n_dates=60)

    sub = extract_subcells_from_tile_npz(str(dev_raw / "w_TUSA01.npz"))
    assert sub is not None and sub["feature_names"] == list(FEATURE_NAMES_S2_18_AUX)
    assert sub["X"].shape[1] == 21

    build_cache_bundle(str(dev_raw), str(dev_out), exclude_countries=("IND",))
    build_cache_bundle(str(ind_raw), str(ind_out), exclude_countries=())

    val_sets, unseen_sets, locked_sets = [], [], []
    for k_dates in (10, 30, 60):
        data = load_decoupled_cache(
            str(tmp_path / f"work_{k_dates}"),
            extra_dirs=(str(dev_out),),
            locked_dirs=(str(ind_out),),
            curve_dates=k_dates,
        )
        assert data is not None and data["X"].shape[1] == 21
        sp = build_split_assignments(
            data["countries"],
            data["lat"],
            data["lon"],
            days=data["days"],
            locked_countries=FIXED_LOCKED_TEST_COUNTRIES,
            fixed_val_countries=FIXED_VAL_COUNTRIES,
            fixed_unseen_test_countries=FIXED_UNSEEN_TEST_COUNTRIES,
        )
        validate_strict_locked_splits(
            sp,
            data["countries"],
            data["lat"],
            data["lon"],
            min_unseen_country_test=1,
            min_forward_test=1,
        )
        val_sets.append(set(data["countries"][sp["val"]].tolist()))
        unseen_sets.append(set(data["countries"][sp["unseen_country_test"]].tolist()))
        locked_sets.append(set(data["countries"][sp["locked_test"]].tolist()))

    assert val_sets[0] == val_sets[1] == val_sets[2] == {"ITA", "MAR"}
    assert unseen_sets[0] == unseen_sets[1] == unseen_sets[2] == {"AUS", "KOR"}
    assert locked_sets[0] == locked_sets[1] == locked_sets[2] == {"IND"}


def test_make_world_18band_60d_pilot_and_locked_ind_compile(tmp_path):
    for mode in ("pilot_dev", "locked_ind"):
        res = subprocess.run(
            [
                sys.executable,
                "LandUse/scripts/make_world.py",
                "--mode",
                mode,
                "--owner",
                "adarshpradeep17",
                "--nmax",
                "60",
                "--shards",
                "6",
                "--no-push",
                "--out-dir",
                str(tmp_path),
            ],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, res.stderr
    assert os.path.isfile(str(tmp_path / "pilot_dev_0" / "world.py"))
    assert os.path.isfile(str(tmp_path / "pilot_dev_5" / "world.py"))
    assert os.path.isfile(str(tmp_path / "locked_ind_0" / "world.py"))
    assert os.path.isfile(str(tmp_path / "locked_ind_3" / "world.py"))


def test_exact_masked_pool_320_matches_full_res_and_zero_bleed():
    """_exact_masked_pool_320 must match exact masked full-res average with zero nodata bleed."""
    import pathlib
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    s2_src = pathlib.Path("LandUse/scripts/s2_bands13_extract.py").read_text(encoding="utf-8").split('if __name__ == "__main__"')[0]
    w_src = pathlib.Path("LandUse/scripts/world_extract.py").read_text(encoding="utf-8").split('if __name__ == "__main__"')[0]
    ns: dict = {}
    exec(compile(s2_src + "\n" + w_src, "world_test_pool", "exec"), ns)

    rng = np.random.default_rng(7)
    H = W = 640
    arr = rng.integers(1000, 4000, size=(H, W), dtype=np.uint16)
    arr[:120, :] = 0  # sharp swath border of nodata zeros

    with MemoryFile() as mf:
        with mf.open(driver="GTiff", height=H, width=W, count=1, dtype="uint16", crs="EPSG:32638", transform=from_origin(500000, 3000000, 20, 20)) as dst:
            dst.write(arr, 1)
        with mf.open() as f:
            pooled = ns["_exact_masked_pool_320"](f, 1000, out_hw=320)

    blk = arr.astype(np.float64).reshape(320, 2, 320, 2)
    v = blk > 0
    val = np.where(v, np.clip(blk - 1000.0, 1.0, 30000.0), 0.0)
    cnt = v.sum(axis=(1, 3))
    gt = np.where(cnt > 0, val.sum(axis=(1, 3)) / np.maximum(cnt, 1), 0.0).astype(np.float32)

    assert np.allclose(pooled, gt, atol=1e-5, rtol=0)
    assert int((pooled[:60, :] > 0).sum()) == 0  # strictly zero nodata bleed into full zero rows


def test_fixed_plume_pilot_list_excludes_val_and_test_countries():
    """Dev plume allowlist must strictly exclude validation, unseen-test, and locked countries."""
    from scripts.extract_subcell_cache import FIXED_PLUME_PILOT_COUNTRIES, FIXED_PLUME_PILOT_TILES

    forbidden = set(FIXED_VAL_COUNTRIES) | set(FIXED_UNSEEN_TEST_COUNTRIES) | set(FIXED_LOCKED_TEST_COUNTRIES)
    assert len(FIXED_PLUME_PILOT_TILES) == 16
    assert set(FIXED_PLUME_PILOT_COUNTRIES) == set(FIXED_PLUME_PILOT_TILES)
    for tile, ctry in FIXED_PLUME_PILOT_COUNTRIES.items():
        assert ctry not in forbidden, f"Tile {tile} from held-out country {ctry} leaked into dev plume list"


def test_l1c_same_platform_orbit_matching():
    """Reproduce and verify fix for Riyadh 38RQN & Neyveli 44PLT cross-orbit L1C mismatches."""
    import pathlib

    s2_src = pathlib.Path("LandUse/scripts/s2_bands13_extract.py").read_text(encoding="utf-8").split('if __name__ == "__main__"')[0]
    w_src = pathlib.Path("LandUse/scripts/world_extract.py").read_text(encoding="utf-8").split('if __name__ == "__main__"')[0]
    ns: dict = {}
    exec(compile(s2_src + "\n" + w_src, "world_test_l1c", "exec"), ns)

    # Simulated GCS candidates for 38RQN 20250317: both S2A R049 (75.5% nodata) and S2B R006 (full)
    cands = {
        "20250317": [
            ("tiles/38/R/QN/S2A_MSIL1C_20250317T073021_N0511_R049_T38RQN_20250317T083043.SAFE/", "0511", 49, "S2A", "073021"),
            ("tiles/38/R/QN/S2B_MSIL1C_20250317T071619_N0511_R006_T38RQN_20250317T091334.SAFE/", "0511", 6, "S2B", "071619"),
        ]
    }
    picked_l2a_s2b = {"day": "20250317", "sat": "S2B", "obs_time": "073257"}
    matched = ns["match_l1c_product"](cands, picked_l2a_s2b)
    assert matched is not None
    assert matched[2] == 6 and matched[3] == "S2B"


def test_joint_pixel_masking_drops_partial_l1c_zero_subcells(tmp_path):
    """Sub-cells where SCL & L2A are clear/positive but >50% L1C pixels are 0 must be dropped."""
    from scripts.extract_subcell_cache import FIXED_PLUME_PILOT_TILES

    fpath = tmp_path / "w_39RVK.npz"
    _write_18band_tile(str(fpath), "BHR", 26.18, 50.62, n_dates=6)
    z = dict(np.load(fpath, allow_pickle=False))
    X = z["X"].copy()
    # Cell (0, 0) spans pixels [0:2, 0:2] -> zero out 3 of 4 L1C pixels (valid_frac = 0.25 < 0.50)
    X[0, 12:, 0, 0] = 0
    X[0, 12:, 0, 1] = 0
    X[0, 12:, 1, 0] = 0
    # Cell (0, 1) spans pixels [0:2, 2:4] -> zero out 1 of 4 L1C pixels (valid_frac = 0.75 >= 0.50)
    X[0, 12:, 0, 2] = 0
    z["X"] = X
    np.savez(fpath, **z)

    sub = extract_subcells_from_tile_npz(str(fpath), min_valid_frac=0.50)
    assert sub is not None
    st = sub.pop("_stats")
    assert st["n_l1_zero_on_valid_l2_px"] == 4
    pairs_t0 = {(int(r), int(c)) for t, r, c in zip(sub["days"], sub["cell_r"], sub["cell_c"]) if t == sub["days"][0]}
    assert (0, 0) not in pairs_t0
    assert (0, 1) in pairs_t0
    row01 = np.where((sub["days"] == sub["days"][0]) & (sub["cell_r"] == 0) & (sub["cell_c"] == 1))[0][0]
    assert np.isclose(sub["valid_frac"][row01], 0.75)

    # Also write an unlisted tile and confirm strict fixed-plume-list filtering skips it
    _write_18band_tile(str(tmp_path / "w_UNLISTED.npz"), "USA", 33.0, -83.8, n_dates=6)
    out_dir = tmp_path / "packed"
    manifest = build_cache_bundle(
        str(tmp_path),
        str(out_dir),
        exclude_countries=("IND",),
        min_valid_frac=0.50,
        allowed_plume_tiles=FIXED_PLUME_PILOT_TILES,
        enforce_fixed_plume_list=True,
    )
    assert manifest["plume_tiles_saved"] == ["39RVK"]
    plume = np.load(out_dir / "plume_tiles_343m.npz", allow_pickle=False)
    assert "39RVK__X" in plume and "UNLISTED__X" not in plume


def test_ten_shard_extractor_resume_and_failure_logging(tmp_path):
    """Verify 10-shard split (6 pilot + 4 locked IND), per-tile checkpointing, failure CSV, and resume."""
    from scripts.shard_extractor import estimate_shard_plan, get_shard_place_indices, run_shard_extraction

    # Synthetic `places` list matching 58 IND places + 100+ non-IND places
    pl = [("TN", "IND", 11.5, 79.4) if i < 16 else (("other", "IND", 20.0, 78.0) if i < 58 else ("plant", "USA", 33.0, -84.0)) for i in range(200)]
    p_all = [get_shard_place_indices(pl, mode="pilot", shard=s, shards=6, max_pilot_tiles=100) for s in range(6)]
    i_all = [get_shard_place_indices(pl, mode="locked_ind", shard=s, shards=4) for s in range(4)]
    assert sum(len(x) for x in p_all) == 100 and all(16 <= len(x) <= 17 for x in p_all)
    assert sum(len(x) for x in i_all) == 58 and all(14 <= len(x) <= 15 for x in i_all)
    plan = estimate_shard_plan(pl)
    assert plan["n_shards_total"] == 10 and plan["totals"]["total_places"] == 158
    assert all(r["fits_under_9h_serial"] for r in plan["shards"])
    p0 = p_all[0]

    calls: list[int] = []
    fail_once = {p0[1]}

    def fake_world_tile(job):
        n, kind, ctry, lat0, lon0, nmax, out_dir, th, stop_ts, done = job
        calls.append(n)
        if n in fail_once:
            fail_once.remove(n)
            return n, "time limit"
        if n == p0[2]:
            return n, "only 2 clear scenes"
        tname = f"39RVK" if n == p0[0] else f"TILE{n}"
        _write_18band_tile(os.path.join(out_dir, f"w_{tname}.npz"), ctry, lat0, lon0, n_dates=6)
        return n, {"tile": tname, "kind": kind, "country": ctry, "scenes": 6, "errors": 0}

    out_root = tmp_path / "shard0"
    m1 = run_shard_extraction(
        mode="pilot",
        shard=0,
        shards=6,
        pl=pl,
        th=None,
        world_tile_fn=fake_world_tile,
        out_root=str(out_root),
        max_workers=1,
        min_valid_frac=0.50,
    )
    assert m1["paused_for_budget"] is True
    assert os.path.isfile(out_root / "shard_state_0.json")
    assert os.path.isfile(out_root / "shard_failures_0.csv")
    calls_before_resume = len(calls)

    # Re-run: p0[0] must NOT be repeated, p0[1] (transient time limit) MUST be retried, p0[2] stays permanently skipped once reached
    m2 = run_shard_extraction(
        mode="pilot",
        shard=0,
        shards=6,
        pl=pl,
        th=None,
        world_tile_fn=fake_world_tile,
        out_root=str(out_root),
        max_workers=1,
        min_valid_frac=0.50,
    )
    assert p0[0] not in calls[calls_before_resume:]
    assert p0[1] in calls[calls_before_resume:]
    assert m2["skipped_on_resume"] >= 1
    assert "39RVK" in m2["plume_tiles_saved"]
