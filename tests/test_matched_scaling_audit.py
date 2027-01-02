"""Gate A unit & E2E tests for Fixes 1-6 (India 250 km buffer, calendar label cutoff, nested scaling, strict checkpoints, full OOF, solar+date LGBM)."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from phase0.splits import label_cutoff_mask, label_cutoff_rule_dict
from scripts.kaggle_worldnet_dev import main as kaggle_worldnet_main
from worldnet.ablation_step2 import (
    _run_one_fold_variant,
    build_checkpoint_signature,
    load_verified_checkpoint,
)
from worldnet.cv import (
    build_fixed_dev_tile_kfolds,
    load_india_metadata_coords,
    solar_date_feature_names,
)
from worldnet.dataset import (
    apply_dev_label_cutoff,
    build_batch,
    compute_train_stats,
    load_worldnet_dataset_from_tiles,
)
from worldnet.stage3_eval import build_stage3_variants


def _make_tile(
    path: Path,
    country: str,
    lat: float,
    lon: float,
    days: list[int] | None = None,
    seed: int = 0,
    extreme_post_cutoff: bool = False,
) -> None:
    rng = np.random.default_rng(seed)
    d_arr = np.sort(
        np.array(
            days if days is not None else [20220115, 20220610, 20230315, 20231225, 20240831, 20240901, 20241224, 20241225],
            dtype=np.int64,
        )
    )
    n_d = len(d_arr)
    X = rng.integers(900, 3100, size=(n_d, 18, 320, 320), dtype=np.uint16)
    scl = np.full((n_d, 320, 320), 4, dtype=np.uint8)
    sig = rng.normal(0.0, 1.0, size=(n_d, 1, 20, 20)).astype(np.float32)
    Y = np.zeros((n_d, 6, 3, 20, 20), dtype=np.float32)
    for h in range(6):
        Y[:, h, 0] = (20.0 + 8.0 * sig[:, 0]) * 1e-6
        Y[:, h, 1] = (-15.0 + 6.0 * sig[:, 0]) * 1e-6
        Y[:, h, 2] = (32.0 + 3.0 * sig[:, 0]) * 1e-3
    if extreme_post_cutoff:
        # Inject massive sentinel in 2024-12-25 lead 5..120 to verify stats/batch never see leaked targets
        pos = np.where(d_arr == 20241225)[0]
        if len(pos):
            Y[pos[0], 1:, :, :, :] = 1e2
    sun = rng.uniform(35.0, 70.0, size=(n_d,)).astype(np.float32)
    tiers = np.full(n_d, 60, dtype=np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, X=X, scl=scl, Y=Y, day=d_arr, sun=sun, lat=lat, lon=lon, country=country, curve_tier=tiers)


def test_fix1_india_metadata_buffer_and_missing_file_fail(tmp_path: Path):
    # Missing or empty India metadata file must fail loudly
    with pytest.raises(FileNotFoundError):
        load_india_metadata_coords(tmp_path / "missing_ind.csv")

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_india_metadata_coords(empty_csv)

    ind_csv = tmp_path / "ind_coords.csv"
    pd.DataFrame([{"tile_id": "44PLT", "country": "IND", "lat": 11.5, "lon": 79.5}]).to_csv(ind_csv, index=False)

    root = tmp_path / "pilot_shard_0"
    # Tile inside 250 km of India (12.8, 80.2 is ~163 km from (11.5, 79.5)) -> MUST be excluded
    _make_tile(root / "w_NEARIND.npz", "LKA", 9.8, 80.0, seed=1)  # ~197 km from (11.5, 79.5)
    # 7 far-away dev tiles
    far_tiles = [
        ("w_USA1.npz", "USA", 35.0, -110.0),
        ("w_USA2.npz", "USA", 42.0, -95.0),
        ("w_BRA1.npz", "BRA", -10.0, -55.0),
        ("w_BRA2.npz", "BRA", -22.0, -45.0),
        ("w_JPN1.npz", "JPN", 36.0, 138.0),
        ("w_CAN1.npz", "CAN", 52.0, -115.0),
        ("w_DEU1.npz", "DEU", 51.0, 10.0),
    ]
    for i, (fn, ctry, la, lo) in enumerate(far_tiles):
        _make_tile(root / fn, ctry, la, lo, seed=10 + i)

    ds = load_worldnet_dataset_from_tiles([str(root)], exclude_countries=("IND",))
    kf = build_fixed_dev_tile_kfolds(ds, n_folds=5, buffer_km=250.0, india_coords_file=ind_csv, seed=2026)

    removed_ids = {r["tile_id"] for r in kf["india_buffer_removed"]}
    assert "NEARIND" in removed_ids
    assert kf["min_eligible_to_india_km"] >= 250.0
    for fi in kf["folds"]:
        all_fold_tiles = set(fi["train_tiles"]) | set(fi["early_tiles"]) | set(fi["val_tiles"])
        assert "NEARIND" not in all_fold_tiles


def test_fix2_calendar_label_cutoff_year_boundary_and_stats_masking(tmp_path: Path):
    leads = (0, 5, 15, 30, 60, 120)
    days = [
        20231225,  # +7d = 2024-01-01 <= 2024-12-31 (all leads valid!)
        20240831,  # +122d = 2024-12-31 -> lead 120 valid!
        20240901,  # +122d = 2025-01-01 -> lead 120 INVALID, <=60 valid!
        20241224,  # +7d = 2024-12-31 -> lead 0,5 valid; 15..120 INVALID!
        20241225,  # +7d = 2025-01-01 -> YEAR BOUNDARY: ONLY lead 0 valid, 5..120 INVALID!
        20241231,  # lead 0 valid; 5..120 INVALID!
        20250101,  # ALL leads INVALID!
    ]
    m = label_cutoff_mask(days, leads_days=leads, cutoff_date=dt.date(2024, 12, 31))
    assert list(m[0]) == [True, True, True, True, True, True]
    assert list(m[1]) == [True, True, True, True, True, True]
    assert list(m[2]) == [True, True, True, True, True, False]
    assert list(m[3]) == [True, True, False, False, False, False]
    assert list(m[4]) == [True, False, False, False, False, False]  # 2024-12-25 + 7d = 2025-01-01
    assert list(m[5]) == [True, False, False, False, False, False]
    assert list(m[6]) == [False, False, False, False, False, False]

    # Verify extreme sentinel injected at 2024-12-25 (leads 5..120) is masked before stats, batch & LGBM
    sh = tmp_path / "pilot_shard_0"
    _make_tile(sh / "w_T1.npz", "USA", 35.0, -110.0, days=days, seed=3, extreme_post_cutoff=True)
    ds = load_worldnet_dataset_from_tiles([str(sh)], exclude_countries=("IND",))
    st = compute_train_stats(ds, np.array([0, 1, 2, 3, 4, 5]), "cpu", label_cutoff_date=dt.date(2024, 12, 31))
    # Sentinel was 1e2 * 1e6 -> to_scale ~ 20; masked -> hi must stay small
    assert float(st["hi"].max()) < 10.0
    _, y_b = build_batch(ds, np.array([4]), st, "cpu", train=False, label_cutoff_date=dt.date(2024, 12, 31))
    assert torch.isfinite(y_b[0, 0]).all()
    assert torch.isnan(y_b[0, 1:]).all()

    audit = apply_dev_label_cutoff(ds, cutoff_date=dt.date(2024, 12, 31))
    assert audit["total_masked_cell_gas_entries"] > 0
    assert np.isnan(ds["Y"][4, 1:]).all()


def test_fix4_checkpoint_signature_mismatch_refused(tmp_path: Path):
    sh = tmp_path / "pilot_shard_0"
    _make_tile(sh / "w_USA1.npz", "USA", 35.0, -110.0, seed=1)
    _make_tile(sh / "w_BRA1.npz", "BRA", -10.0, -55.0, seed=2)
    ds = load_worldnet_dataset_from_tiles([str(sh)], exclude_countries=("IND",))
    fi = {
        "fold": 0,
        "train_idx": np.array([0, 1, 2, 3, 4]),
        "early_idx": np.array([5]),
        "val_idx": np.array([8, 9, 10]),
        "train_tiles": ["USA1"],
        "early_tiles": ["USA1"],
        "val_tiles": ["BRA1"],
    }
    var = dict(build_stage3_variants(0.0)[3])  # narrow_no_land
    rule = label_cutoff_rule_dict(dt.date(2024, 12, 31))
    ckpt_dir = tmp_path / "ckpts"
    res = _run_one_fold_variant(
        ds, fi, var, epochs=1, patience=2, checkpoint_dir=ckpt_dir, device="cpu", seed=42,
        scale_name="scale_85", label_rule=rule, commit_hash="abc1234",
    )
    assert res["completed"] is True
    ckpt_path = ckpt_dir / "narrow_no_land_fold0.pt"

    # Matching load succeeds cleanly
    exp_sig = build_checkpoint_signature(fi, var, "scale_85", rule, "abc1234", 42)
    loaded = load_verified_checkpoint(ckpt_path, exp_sig)
    assert loaded["checkpoint_signature"]["commit_hash"] == "abc1234"

    # Mismatch on ANY of commit_hash, fold, train_tile_ids, label_rule must raise RuntimeError
    bad_commit = {**exp_sig, "commit_hash": "deadbeef"}
    bad_fold = {**exp_sig, "fold": 1}
    bad_tiles = {**exp_sig, "train_tile_ids": ["OTHER"]}
    bad_rule = {**exp_sig, "label_rule": {"cutoff_date": "2023-12-31"}}
    for bad in (bad_commit, bad_fold, bad_tiles, bad_rule):
        with pytest.raises(RuntimeError, match="Checkpoint signature mismatch"):
            load_verified_checkpoint(ckpt_path, bad)

    # Also verify _run_one_fold_variant itself refuses on commit mismatch
    with pytest.raises(RuntimeError, match="Checkpoint signature mismatch"):
        _run_one_fold_variant(
            ds, fi, var, epochs=1, patience=2, checkpoint_dir=ckpt_dir, device="cpu", seed=42,
            scale_name="scale_85", label_rule=rule, commit_hash="other_sha",
        )


def test_fixes_3_5_6_and_gate_c_end_to_end(tmp_path: Path):
    assert "sun_elev" in solar_date_feature_names()
    ind_csv = tmp_path / "india_coords.csv"
    pd.DataFrame([{"tile_id": "44PLT", "country": "IND", "lat": 11.57, "lon": 79.45}]).to_csv(ind_csv, index=False)

    # Build nested shard directories: pilot_shard_0 (10 far tiles + 1 near-IND + 1 AUS unseen),
    # exp500_00 (3 extra far tiles), exp500_20 (3 extra far tiles)
    p_dir = tmp_path / "pilot_shard_0"
    e1_dir = tmp_path / "exp500_00"
    e2_dir = tmp_path / "exp500_20"

    pilot_specs = [
        ("w_USA1.npz", "USA", 35.0, -110.0),
        ("w_USA2.npz", "USA", 42.0, -95.0),
        ("w_USA3.npz", "USA", 30.0, -82.0),
        ("w_CAN1.npz", "CAN", 50.0, -115.0),
        ("w_CAN2.npz", "CAN", 54.0, -95.0),
        ("w_BRA1.npz", "BRA", -10.0, -55.0),
        ("w_BRA2.npz", "BRA", -22.0, -45.0),
        ("w_JPN1.npz", "JPN", 36.0, 138.0),
        ("w_JPN2.npz", "JPN", 43.0, 142.0),
        ("w_DEU1.npz", "DEU", 51.0, 10.0),
        ("w_LKA_BUF.npz", "LKA", 9.8, 80.0),   # < 250 km from India -> excluded
        ("w_AUS_UN.npz", "AUS", -33.0, 150.0), # Unseen country -> excluded
    ]
    for i, (fn, ctry, la, lo) in enumerate(pilot_specs):
        _make_tile(p_dir / fn, ctry, la, lo, seed=100 + i)

    for i, (fn, ctry, la, lo) in enumerate([
        ("w_FRA1.npz", "FRA", 47.0, 2.0),
        ("w_MEX1.npz", "MEX", 20.0, -100.0),
        ("w_ZAF1.npz", "ZAF", -26.0, 28.0),
    ]):
        _make_tile(e1_dir / fn, ctry, la, lo, seed=200 + i)

    for i, (fn, ctry, la, lo) in enumerate([
        ("w_CHN1.npz", "CHN", 35.0, 114.0),
        ("w_CHL1.npz", "CHL", -33.0, -70.0),
        ("w_GBR1.npz", "GBR", 53.0, -1.5),
    ]):
        _make_tile(e2_dir / fn, ctry, la, lo, seed=300 + i)

    # Gate C dry-run check
    dry_out = tmp_path / "dry_out"
    rc_dry = kaggle_worldnet_main([
        "--tile-dirs", str(p_dir), str(e1_dir), str(e2_dir),
        "--out-dir", str(dry_out),
        "--india-coords-file", str(ind_csv),
        "--dry-run-audit",
        "--cpu-only",
    ])
    assert rc_dry == 0
    dry_rep = json.loads((dry_out / "dry_run_gate_c.json").read_text(encoding="utf-8"))
    assert dry_rep["status"] == "PASS"
    assert dry_rep["all_leak_assertions_passed"] is True
    assert dry_rep["filtering_counts"]["n_near_india_removed"] == 1
    assert dry_rep["filtering_counts"]["n_unseen_country_removed"] == 1
    assert dry_rep["filtering_counts"]["n_fixed_pilot_eval_tiles"] == 10
    assert dry_rep["filtering_counts"]["n_eligible_tiles"] == 16

    # Full matched-scaling execution on CPU
    ms_out = tmp_path / "ms_out"
    rc_ms = kaggle_worldnet_main([
        "--tile-dirs", str(p_dir), str(e1_dir), str(e2_dir),
        "--out-dir", str(ms_out),
        "--india-coords-file", str(ind_csv),
        "--matched-scaling-gpu",
        "--step2-epochs", "1",
        "--step2-patience", "2",
        "--lgbm-estimators", "8",
        "--n-boot", "20",
        "--cpu-only",
    ])
    assert rc_ms == 0
    res = json.loads((ms_out / "matched_scaling_results.json").read_text(encoding="utf-8"))
    assert res["pool_sizes"] == {"scale_85": 10, "scale_250": 13, "scale_all": 16}
    assert set(res["frozen_models"]) == {
        "season_only", "solar_date_lgbm", "lightgbm_toscale_reg", "narrow_no_land", "mix_narrow_no_land", "mix_early_cal"
    }

    # Verify full OOF predictions (zero subsampling) and identical eval tiles across scales
    t85 = pd.read_csv(ms_out / "tiles_scale_85.csv")
    t250 = pd.read_csv(ms_out / "tiles_scale_250.csv")
    tall = pd.read_csv(ms_out / "tiles_scale_all.csv")
    assert set(t85[t85["role"] == "val"]["tile_id"]) == set(t250[t250["role"] == "val"]["tile_id"]) == set(tall[tall["role"] == "val"]["tile_id"])
    assert "LKA_BUF" not in set(tall["tile_id"])
    assert "AUS_UN" not in set(tall["tile_id"])

    n_rows_list = [res["oof_exports"][s]["n_rows"] for s in ("scale_85", "scale_250", "scale_all")]
    assert len(set(n_rows_list)) == 1 and n_rows_list[0] > 0
    for s in ("scale_85", "scale_250", "scale_all"):
        exp_path = Path(res["oof_exports"][s]["path"])
        assert exp_path.exists()
