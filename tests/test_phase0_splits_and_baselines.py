"""Tests for Phase 0 audit, spectral contract, locked splits, baselines, and bootstrap protocol."""
from pathlib import Path
import numpy as np
import pytest

from scripts.audit_phase0 import load_spectral_contract, run_audit
from phase0.splits import (
    assert_no_crutch_features,
    build_split_assignments,
    make_country_folds,
    spatial_buffer_mask,
    temporal_split_mask,
    validate_strict_locked_splits,
)
from phase0.baselines import (
    HORIZONS_DAYS,
    LatDoyBaseline,
    LightGBMBandsBaseline,
    LocationOnlyBaseline,
    SeasonOnlyBaseline,
    WrongDayControl,
)
from phase0.eval_protocol import evaluate_multi_horizon, paired_tile_block_bootstrap

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_spectral_contract_and_phase0_audit():
    cfg = load_spectral_contract()
    assert cfg["sentinel5p_supervision"]["zero_is_invalid"] is False
    assert cfg["sentinel5p_supervision"]["preserve_negative_retrievals"] is True
    assert cfg["modis_so2_ablation_only"]["allowed_in_main_s2_deliverable"] is False
    assert cfg["evaluation_splits"]["locked_test_countries"] == ["IND"]
    assert cfg["evaluation_splits"]["border_buffer_km"] == 250.0

    report = run_audit(REPO_ROOT)
    assert report["contract_loaded"] is True
    assert report["secrets"]["head_clean"] is True
    assert report["band_lineage"]["world_extract_py"]["wb_channels"] == 15
    assert report["band_lineage"]["s2_bands13_extract_py"]["boa_offset_baseline_ge_4_handled"] is True
    assert report["so2_trace"]["legacy_gee_clamps_to_zero"] is True
    assert report["so2_trace"]["s2_bands13_preserves_signed_s5p"] is True


def test_assert_no_crutch_features_blocks_coords_and_s5p():
    assert_no_crutch_features(["B1", "B2", "B11", "NDVI_dry", "sun_el"])
    for bad in (["lat"], ["lon"], ["B1", "clim_no2"], ["s5p_prev"], ["era5_blh"], ["country"]):
        with pytest.raises(ValueError, match="Forbidden crutch"):
            assert_no_crutch_features(bad)


def test_locked_india_and_250km_buffer_and_forward_time():
    countries = np.array(["IND", "IND", "NPL", "LKA", "USA", "DEU", "BRA", "JPN"])
    # NPL (27.7, 85.3) & LKA (7.0, 80.0) are close to IND test tiles vs distant ones; put one IND tile at (11.0, 78.0) and one near border
    lats = np.array([11.0, 26.8, 27.6, 7.8, 40.0, 51.0, -15.0, 36.0])
    lons = np.array([78.0, 85.0, 85.3, 80.0, -100.0, 10.0, -47.0, 138.0])
    days = np.array([20230501, 20250601, 20230501, 20230501, 20230501, 20230501, 20230501, 20250601])

    folds = make_country_folds(countries, n_folds=5, locked_countries=("IND",), test_fold=0)
    assert np.all(folds[countries == "IND"] == 0)
    assert np.all(folds[countries != "IND"] != 0)

    near_ind = spatial_buffer_mask(lats, lons, countries == "IND", buffer_km=250.0)
    assert near_ind[2]  # NPL (27.6, 85.3) is < 100 km from IND (26.8, 85.0)

    splits = build_split_assignments(countries, lats, lons, days=days, val_fold=1)
    # Near-IND tile and 2025 tiles must NEVER enter train
    assert not splits["train"][2]
    assert not splits["train"][7]
    assert not np.any(splits["train"] & (countries == "IND"))
    # Locked IND test evaluates only on forward 2025+ indices when time split applied
    assert splits["locked_test"][1] and not splits["locked_test"][0]

    tm = temporal_split_mask(days)
    assert tm["is_dev"][0] and not tm["is_dev"][1]
    assert tm["is_test_time"][1] and not tm["is_test_time"][0]


def test_baselines_and_paired_tile_bootstrap_protocol():
    rng = np.random.default_rng(7)
    n_tiles, n_dates = 12, 10
    n = n_tiles * n_dates
    tile_ids = np.repeat([f"t{i}" for i in range(n_tiles)], n_dates)
    days = np.tile(np.array([20210101 + 100 * m + 1 for m in range(n_dates)]), n_tiles)
    lats = np.repeat(np.linspace(-20.0, 45.0, n_tiles), n_dates)
    lons = np.repeat(np.linspace(-80.0, 120.0, n_tiles), n_dates)

    # Synthetic spectral signal correlated with target
    X = rng.normal(0.0, 1.0, size=(n, 6)).astype(np.float32)
    fnames = ["B1", "B2", "B4", "B8", "B11", "B12"]
    doy_phase = np.sin(2.0 * np.pi * (np.arange(n) % n_dates) / 10.0)
    y_true = (1.5 * X[:, 0] - 0.8 * X[:, 2] + 0.6 * doy_phase + rng.normal(0, 0.2, n)).astype(np.float32)

    tr = np.arange(n) < 80
    te = ~tr

    s_base = SeasonOnlyBaseline().fit(days[tr], y_true[tr])
    lat_base = LatDoyBaseline().fit(lats[tr], days[tr], y_true[tr])
    loc_base = LocationOnlyBaseline(n_neighbors=3).fit(lats[tr], lons[tr], y_true[tr])
    lgb_base = LightGBMBandsBaseline(n_estimators=40, min_child_samples=5).fit(X[tr], y_true[tr], fnames)

    p_season = s_base.predict(days[te])
    p_lat = lat_base.predict(lats[te], days[te])
    p_loc = loc_base.predict(lats[te], lons[te])
    p_lgb = lgb_base.predict(X[te])

    wrong_idx = WrongDayControl.select_indices(tile_ids, days, seed=0)
    assert np.all(days[wrong_idx] != days)

    df = evaluate_multi_horizon(
        {("NO2", h): y_true[te] for h in HORIZONS_DAYS[:2]},
        {
            "season_only": {("NO2", h): p_season for h in HORIZONS_DAYS[:2]},
            "lat_doy": {("NO2", h): p_lat for h in HORIZONS_DAYS[:2]},
            "location_only": {("NO2", h): p_loc for h in HORIZONS_DAYS[:2]},
            "lightgbm_bands": {("NO2", h): p_lgb for h in HORIZONS_DAYS[:2]},
        },
        tile_ids[te],
        n_boot=200,
    )
    lgb_rows = df[df["model"] == "lightgbm_bands"]
    assert len(lgb_rows) == 2
    assert bool(lgb_rows["beats_season_95ci"].all())
    assert (lgb_rows["R2"] > 0.5).all()

    boot = paired_tile_block_bootstrap(y_true[te], p_lgb, p_season, tile_ids[te], n_boot=200)
    assert boot["delta_r2_lo"] > 0.0 and boot["skill_lo"] > 0.0


def test_validate_strict_locked_splits_raises_when_missing_ind_tn_or_val():
    c_no_ind = np.array(["SAU", "ZAF", "DEU", "USA"])
    lats = np.array([24.9, -23.6, 51.8, 33.0])
    lons = np.array([47.0, 27.6, 14.4, -83.8])
    days = np.array([20230101, 20230101, 20230101, 20230101])
    sp = build_split_assignments(c_no_ind, lats, lons, days=days, val_fold=1)
    with pytest.raises(RuntimeError, match="Missing locked India"):
        validate_strict_locked_splits(sp, c_no_ind, lats, lons)

    c_no_tn = np.array(["IND", "SAU", "ZAF", "DEU"])
    lats_no_tn = np.array([24.1, 24.9, -23.6, 51.8])
    lons_no_tn = np.array([82.6, 47.0, 27.6, 14.4])
    days_ind = np.array([20250601, 20230101, 20230101, 20230101])
    sp2 = build_split_assignments(c_no_tn, lats_no_tn, lons_no_tn, days=days_ind, val_fold=1)
    with pytest.raises(RuntimeError, match="Missing locked Tamil Nadu"):
        validate_strict_locked_splits(sp2, c_no_tn, lats_no_tn, lons_no_tn)

    c_tn = np.array(["IND", "SAU", "ZAF"])
    lats_tn = np.array([11.5, 24.9, -23.6])
    lons_tn = np.array([79.4, 47.0, 27.6])
    days_empty_val = np.array([20250601, 20230101, 20230101])
    sp3 = build_split_assignments(c_tn, lats_tn, lons_tn, days=days_empty_val, n_folds=5, val_fold=4)
    with pytest.raises(RuntimeError, match="Validation split"):
        validate_strict_locked_splits(sp3, c_tn, lats_tn, lons_tn)

    # Restored gates: missing unseen-country test or missing forward time split must fail
    sp_no_fwd = build_split_assignments(c_tn, lats_tn, lons_tn, days=days_empty_val, val_fold=1, fixed_unseen_test_countries=("ZAF",))
    with pytest.raises(RuntimeError, match="Forward time split"):
        validate_strict_locked_splits(sp_no_fwd, c_tn, lats_tn, lons_tn, min_unseen_country_test=1, min_forward_test=1)
    sp_no_unseen = build_split_assignments(c_tn, lats_tn, lons_tn, days=days_empty_val, fixed_val_countries=("SAU",), fixed_unseen_test_countries=("GBR",))
    with pytest.raises(RuntimeError, match="Unseen-country test split"):
        validate_strict_locked_splits(sp_no_unseen, c_tn, lats_tn, lons_tn, min_unseen_country_test=1)
