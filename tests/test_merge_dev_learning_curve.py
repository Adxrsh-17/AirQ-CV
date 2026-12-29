"""Tests for strict CPU shard merging, dev-only training mode, S2 band parallelism, and 10/30/60 learning curve."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from phase0.learning_curve import PRE_REGISTERED_LEARNING_CURVE_GATES, run_baseline_learning_curve
from phase0.splits import FIXED_VAL_COUNTRIES, select_nested_curve_tiers
from scripts.extract_subcell_cache import FIXED_PLUME_LOCKED_IND_TILES, FIXED_PLUME_PILOT_TILES
from scripts.kaggle_train_eval import main as kaggle_eval_main
from scripts.merge_shards import EXPECTED_BANDS_18, EXPECTED_FEATURES_21, EXPECTED_LEADS, validate_and_merge_shards


def _write_valid_tile(path: str, country: str, lat: float, lon: float, n_dates: int = 60, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    X = rng.integers(800, 3500, size=(n_dates, 18, 40, 40), dtype=np.uint16)
    scl = np.full((n_dates, 40, 40), 4, dtype=np.uint8)
    # Signed S5P in SI mol/m2 (CO ~0.032 mol/m2 = 32 mmol/m2)
    Y = np.empty((n_dates, 6, 3, 20, 20), dtype=np.float32)
    Y[:, :, 0, :, :] = rng.normal(4e-5, 2e-5, size=(n_dates, 6, 20, 20))
    Y[:, :, 1, :, :] = rng.normal(1e-4, 3e-4, size=(n_dates, 6, 20, 20))
    Y[:, :, 2, :, :] = rng.normal(0.032, 0.005, size=(n_dates, 6, 20, 20))
    P = np.zeros((20, 20), dtype=np.float32)
    days = np.array([20200101 + (i // 10) * 10000 + (i % 10) * 100 + 10 for i in range(n_dates)], dtype=np.int64)
    np.savez(
        path,
        X=X,
        scl=scl,
        Y=Y,
        P=P,
        E=np.empty((0,), dtype=np.float16),
        day=days,
        curve_tier=select_nested_curve_tiers(days),
        sun=np.full(n_dates, 50.0, dtype=np.float32),
        lat=np.float64(lat),
        lon=np.float64(lon),
        country=np.array(country),
        bands=np.array(EXPECTED_BANDS_18),
        leads=np.array(EXPECTED_LEADS),
    )


def _make_shard_dir(
    root: str,
    shard_idx: int,
    mode: str,
    commit: str,
    tiles: list[tuple[str, str, float, float, int]],
    paused: bool = False,
    n_dates: int = 60,
) -> str:
    sdir = os.path.join(root, f"{mode}_{shard_idx}")
    wt = os.path.join(sdir, "world_tiles")
    os.makedirs(wt, exist_ok=True)
    p_idxs = []
    for tname, ctry, lat, lon, p_idx in tiles:
        _write_valid_tile(os.path.join(wt, f"w_{tname}.npz"), ctry, lat, lon, n_dates=n_dates, seed=p_idx + 1)
        p_idxs.append(p_idx)
    with open(os.path.join(sdir, "run_provenance.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "commit": commit,
                "shard_name": f"{mode}_{shard_idx}",
                "mode": mode,
                "shard_idx": shard_idx,
                "band_list": list(EXPECTED_BANDS_18),
                "feature_names": list(EXPECTED_FEATURES_21),
            },
            f,
        )
    with open(os.path.join(sdir, f"shard_state_{shard_idx}.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "mode": mode,
                "shard": shard_idx,
                "target_place_indices": p_idxs,
                "completed_places": [] if paused else p_idxs,
                "permanent_skips": [],
                "paused_for_budget": paused,
            },
            f,
        )
    return sdir


def test_merge_shards_checks_commit_duplicates_dates_units_and_india_isolation(tmp_path):
    commit = "a1242bb90ef4bc6c032296830373a582cc122637"
    p0 = _make_shard_dir(str(tmp_path), 0, "pilot", commit, [("39RVK", "BHR", 26.2, 50.6, 7)])
    p1 = _make_shard_dir(str(tmp_path), 1, "pilot", commit, [("46QBM", "BGD", 24.0, 90.6, 5)])
    i0 = _make_shard_dir(str(tmp_path), 0, "locked_ind", commit, [("44PLT", "IND", 11.57, 79.45, 0)])

    rep_p = validate_and_merge_shards(
        [p0, p1],
        out_dir=str(tmp_path / "merged_pilot"),
        mode="pilot",
        expected_commit=commit,
        expected_n_shards=2,
    )
    assert rep_p["n_tiles_merged"] == 2
    assert rep_p["commit"] == commit
    assert rep_p["units"] == {"NO2": "umol/m2", "SO2": "umol/m2", "CO": "mmol/m2"}
    assert set(rep_p["cache_manifest"]["plume_tiles_saved"]) == {"39RVK", "46QBM"}

    rep_i = validate_and_merge_shards(
        [i0],
        out_dir=str(tmp_path / "merged_ind"),
        mode="locked_ind",
        expected_commit=commit,
        expected_n_shards=1,
    )
    assert rep_i["n_tiles_merged"] == 1
    assert rep_i["cache_manifest"]["plume_tiles_saved"] == ["44PLT"]

    # Reject mixed commit
    p_bad_c = _make_shard_dir(str(tmp_path / "bad_c"), 2, "pilot", "deadbeef", [("17RNM", "USA", 28.4, -80.7, 99)])
    with pytest.raises(ValueError, match="Commit mismatch"):
        validate_and_merge_shards([p0, p_bad_c], str(tmp_path / "m_c"), "pilot", expected_commit=commit)

    # Reject duplicate tile across shards
    p_dup = _make_shard_dir(str(tmp_path / "dup_t"), 2, "pilot", commit, [("39RVK", "BHR", 26.2, 50.6, 8)])
    with pytest.raises(ValueError, match="Duplicate tile"):
        validate_and_merge_shards([p0, p_dup], str(tmp_path / "m_dup"), "pilot", expected_commit=commit)

    # Reject IND leaking into pilot merge
    p_ind = _make_shard_dir(str(tmp_path / "ind_leak"), 2, "pilot", commit, [("44PKC", "IND", 16.0, 78.9, 10)])
    with pytest.raises(ValueError, match="Locked IND tile"):
        validate_and_merge_shards([p0, p_ind], str(tmp_path / "m_ind"), "pilot", expected_commit=commit)

    # Reject duplicate dates within a tile
    p_dupd = _make_shard_dir(str(tmp_path / "dup_d"), 2, "pilot", commit, [("TDUPE", "USA", 33.0, -83.0, 12)])
    z_fp = os.path.join(p_dupd, "world_tiles", "w_TDUPE.npz")
    z_d = dict(np.load(z_fp, allow_pickle=False))
    z_d["day"][1] = z_d["day"][0]
    np.savez(z_fp, **z_d)
    with pytest.raises(ValueError, match="Duplicate acquisition dates"):
        validate_and_merge_shards([p_dupd], str(tmp_path / "m_dupd"), "pilot", expected_commit=commit)

    # Reject paused/incomplete shard when allow_incomplete_shards=False
    p_inc = _make_shard_dir(str(tmp_path / "inc"), 2, "pilot", commit, [("TINC0", "USA", 33.0, -83.0, 15)], paused=True)
    with pytest.raises(ValueError, match="Incomplete shard"):
        validate_and_merge_shards([p_inc], str(tmp_path / "m_inc"), "pilot", expected_commit=commit)


def test_dev_only_mode_runs_without_india_and_blocks_final_tests(tmp_path, monkeypatch):
    import torch

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    commit = "a1242bb90ef4bc6c032296830373a582cc122637"
    p0 = _make_shard_dir(
        str(tmp_path / "raw"),
        0,
        "pilot",
        commit,
        [("TUSA1", "USA", 33.0, -83.8, 1), ("TCHN1", "CHN", 38.0, 114.2, 2), ("TITA1", "ITA", 41.9, 12.5, 3), ("TMAR1", "MAR", 33.5, -7.6, 4)],
        n_dates=12,
    )
    # Keep 2x2 subcells clear per date (16 subcells/date -> 768 total rows) so local CPU test runs in seconds
    for fp in sorted((tmp_path / "raw" / "pilot_0" / "world_tiles").glob("w_*.npz")):
        zd = dict(np.load(fp, allow_pickle=False))
        zd["scl"][:, 4:, :] = 0
        np.savez(fp, **zd)

    dev_merged = tmp_path / "dev_merged"
    validate_and_merge_shards([p0], str(dev_merged), mode="pilot", expected_commit=commit, expected_n_shards=1)

    eval_out = tmp_path / "eval_out"
    # Works cleanly with zero IND data and produces dev-only output blocking final tests
    rc = kaggle_eval_main(["--cache-dir", str(dev_merged), "--out-dir", str(eval_out), "--dev-only", "--cpu-only", "--nn-epochs", "4"])
    assert rc == 0
    res_path = eval_out / "airq_dev_only_results.json"
    assert res_path.is_file()
    out = json.loads(res_path.read_text(encoding="utf-8"))
    assert out["mode"] == "dev_only"
    assert out["cuda_devices"] == ["cpu"]
    assert out["final_test_results"] == "BLOCKED_IN_DEV_ONLY_MODE"
    assert out["split_counts"]["locked_test"] == 0
    assert out["split_counts"]["unseen_country_test"] == 0
    assert out["cqr_no2_horizons"][0]["status"] == "BLOCKED_IN_DEV_ONLY_MODE"
    assert out["plumes_cmfsat"]["status"] == "BLOCKED_IN_DEV_ONLY_MODE"
    assert out["gas_summaries"]["NO2"]["final_test_results_blocked"] is True
    assert out["dev_learning_curve"]["pre_registered_gates"]["uncertainty_unit"] == "tile_block_bootstrap"

    # Must refuse --locked-cache combined with --dev-only
    with pytest.raises(RuntimeError, match="dev-only"):
        kaggle_eval_main(["--cache-dir", str(dev_merged), "--locked-cache", str(dev_merged), "--out-dir", str(eval_out), "--dev-only", "--cpu-only"])


def test_learning_curve_pre_stated_gates_and_location_applicability():
    assert PRE_REGISTERED_LEARNING_CURVE_GATES["uncertainty_unit"] == "tile_block_bootstrap"
    assert PRE_REGISTERED_LEARNING_CURVE_GATES["curve_sizes"] == (10, 30, 60)

    rng = np.random.default_rng(11)
    n_tiles = 6  # 4 train tiles (USA/CHN), 2 val tiles (ITA/MAR)
    n_dates = 60
    N = n_tiles * n_dates
    X = rng.normal(0.15, 0.04, size=(N, 21)).astype(np.float32)
    tile_ids = np.repeat(["TU1", "TU2", "TC1", "TC2", "TI1", "TM1"], n_dates)
    countries = np.repeat(["USA", "USA", "CHN", "CHN", "ITA", "MAR"], n_dates)
    lat = np.repeat([33.0, 35.0, 38.0, 40.0, 41.9, 33.5], n_dates)
    lon = np.repeat([-83.0, -85.0, 114.0, 116.0, 12.5, -7.6], n_dates)
    days_one = np.array([20200101 + (i // 10) * 10000 + (i % 10) * 100 + 10 for i in range(n_dates)])
    days = np.tile(days_one, n_tiles)
    tiers = np.tile(select_nested_curve_tiers(days_one), n_tiles)

    # Plant strong band-0 linear signal on NO2 & CO, zero signal on SO2
    Y = np.zeros((N, 6, 3), dtype=np.float32)
    for h in range(6):
        Y[:, h, 0] = 30.0 + 250.0 * X[:, 0] + rng.normal(0, 2.0, N)
        Y[:, h, 1] = 25.0 + 180.0 * X[:, 1] + rng.normal(0, 2.0, N)
        Y[:, h, 2] = rng.normal(0, 50.0, N)

    tr = np.isin(countries, ["USA", "CHN"])
    va = np.isin(countries, ["ITA", "MAR"])
    res_cross = run_baseline_learning_curve(
        X=X, Y=Y, days=days, curve_tier=tiers, tile_ids=tile_ids, countries=countries,
        lat=lat, lon=lon, train_mask=tr, eval_mask=va, feature_names=list(EXPECTED_FEATURES_21),
        eval_split_name="val", horizons_days=(0, 30), n_boot=100,
    )
    assert res_cross["location_baseline_applies"] is False
    verdicts_60 = {(r["gas"], r["curve_dates"]): r["verdict"] for r in res_cross["lead0_gate_verdicts"]}
    assert verdicts_60[("NO2", 60)] == "PASS"
    assert verdicts_60[("CO", 60)] == "PASS"
    assert verdicts_60[("SO2", 60)] == "FAIL"  # honest S2-only noise rejection

    # Within-region split where train & eval share countries -> location_only applies
    va_same = np.isin(tile_ids, ["TU2", "TC2"])
    tr_same = np.isin(tile_ids, ["TU1", "TC1"])
    res_same = run_baseline_learning_curve(
        X=X, Y=Y, days=days, curve_tier=tiers, tile_ids=tile_ids, countries=countries,
        lat=lat, lon=lon, train_mask=tr_same, eval_mask=va_same, feature_names=list(EXPECTED_FEATURES_21),
        eval_split_name="within_region_dev", horizons_days=(0,), n_boot=80,
    )
    assert res_same["location_baseline_applies"] is True
    assert any(m["model"] == "location_only" for m in res_same["curve_reports"][0]["metrics"])


def test_parallel_bands_world_scene_matches_sequential_identically(tmp_path):
    """Verify `world_scene(..., parallel_bands=True)` returns bit-identical (X, scl) to sequential."""
    import io
    import pathlib
    import rasterio
    from rasterio.transform import from_origin

    s2_src = pathlib.Path("LandUse/scripts/s2_bands13_extract.py").read_text(encoding="utf-8").split('if __name__ == "__main__"')[0]
    w_src = pathlib.Path("LandUse/scripts/world_extract.py").read_text(encoding="utf-8").split('if __name__ == "__main__"')[0]
    ns: dict = {}
    exec(compile(s2_src + "\n" + w_src, "world_par_test", "exec"), ns)

    rng = np.random.default_rng(123)
    href = {}
    scl_path = str(tmp_path / "SCL.tif")
    with rasterio.open(scl_path, "w", driver="GTiff", height=320, width=320, count=1, dtype="uint8", nodata=0, crs="EPSG:32638", transform=from_origin(500000, 3000000, 343.125, 343.125)) as dst:
        dst.write(np.full((320, 320), 4, dtype=np.uint8), 1)
    href["SCL"] = scl_path

    for bi, b in enumerate(ns["L2"]):
        fp = str(tmp_path / f"{b}.tif")
        arr = rng.integers(1000, 4000, size=(320, 320), dtype=np.uint16)
        with rasterio.open(fp, "w", driver="GTiff", height=320, width=320, count=1, dtype="uint16", nodata=0, crs="EPSG:32638", transform=from_origin(500000, 3000000, 343.125, 343.125)) as dst:
            dst.write(arr, 1)
        href[b] = fp

    # Local GTiff bytes returned by mocked `get()` for GCS L1C bands (nodata=None)
    l1_bytes = {}
    for _, k in ns["L1_BANDS_ALL"]:
        buf = io.BytesIO()
        arr = rng.integers(1100, 4500, size=(640, 640), dtype=np.uint16)
        arr[:80, :] = 0
        with rasterio.open(buf, "w", driver="GTiff", height=640, width=640, count=1, dtype="uint16", crs="EPSG:32638", transform=from_origin(500000, 3000000, 171.5625, 171.5625)) as dst:
            dst.write(arr, 1)
        l1_bytes[k] = buf.getvalue()

    def fake_get(url, data=None, tries=6):
        if "fields=items" in url:
            return json.dumps({"items": [{"name": f"IMG_DATA/{k}.jp2"} for k in l1_bytes]}).encode()
        for k, raw in l1_bytes.items():
            if url.endswith(f"{k}.jp2"):
                return raw
        raise AssertionError(f"Unexpected URL: {url}")

    ns["get"] = fake_get
    # Point rasterio.open directly to local file paths when "/vsicurl/" prefix is prepended
    orig_open = rasterio.open
    import unittest.mock as mock

    def _local_open(fp, *a, **kw):
        if isinstance(fp, str) and fp.startswith("/vsicurl/"):
            fp = fp[len("/vsicurl/"):]
        return orig_open(fp, *a, **kw)

    it = {"day": "20240101", "href": href, "base": 5.0, "offset": False}
    l1 = ("tiles/38/R/QN/S2A_MSIL1C_...", "0510", 6, "S2A", "073000")
    with mock.patch("rasterio.open", side_effect=_local_open):
        Xs, scls, _, _ = ns["world_scene"](it, l1, use_18_bands=True, parallel_bands=False)
        Xp, sclp, _, _ = ns["world_scene"](it, l1, use_18_bands=True, parallel_bands=True)
    assert np.array_equal(Xs, Xp) and np.array_equal(scls, sclp)
