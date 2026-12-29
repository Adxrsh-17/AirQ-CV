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
                "4",
                "--no-push",
                "--out-dir",
                str(tmp_path),
            ],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, res.stderr
    assert os.path.isfile(str(tmp_path / "pilot_dev_0" / "world.py"))
    assert os.path.isfile(str(tmp_path / "locked_ind" / "world.py"))
