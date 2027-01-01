"""End-to-end & unit tests for Stage 3 (`narrow_no_land`, `Model 1 Mix`, Deep CORAL, Split CQR, probes & curve)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch

from scripts.kaggle_worldnet_dev import main as kaggle_worldnet_main
from worldnet.architecture import WorldNet
from worldnet.stage3_eval import STAGE3_CORAL_THRESHOLDS, build_stage3_variants


def _make_tile(path: Path, country: str, lat: float, lon: float, n_dates: int = 7, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    days = np.sort(
        np.array([20220115, 20220410, 20220720, 20221015, 20230210, 20230612, 20240118][:n_dates], dtype=np.int64)
    )
    X = rng.integers(900, 3100, size=(n_dates, 18, 320, 320), dtype=np.uint16)
    scl = np.full((n_dates, 320, 320), 4, dtype=np.uint8)
    sig = rng.normal(0.0, 1.0, size=(n_dates, 1, 20, 20)).astype(np.float32)
    Y = np.zeros((n_dates, 6, 3, 20, 20), dtype=np.float32)
    for h in range(6):
        Y[:, h, 0] = (20.0 + 8.0 * sig[:, 0]) * 1e-6
        Y[:, h, 1] = (-15.0 + 6.0 * sig[:, 0]) * 1e-6
        Y[:, h, 2] = (32.0 + 3.0 * sig[:, 0]) * 1e-3
    sun = rng.uniform(35.0, 70.0, size=(n_dates,)).astype(np.float32)
    tiers = np.full(n_dates, 60, dtype=np.int16)
    np.savez(path, X=X, scl=scl, Y=Y, day=days, sun=sun, lat=lat, lon=lon, country=country, curve_tier=tiers)


def test_worldnet_encode_branches_and_return_v():
    torch.manual_seed(0)
    b = {
        "x": torch.randn(2, 18, 80, 80),
        "m": torch.ones(2, 1, 80, 80),
        "cell": torch.randn(2, 18, 20, 20),
        "S": torch.randn(2, 18, 20, 20),
        "Hm": torch.randn(2, 18, 20, 20),
        "Hs": torch.randn(2, 18, 20, 20),
        "Hd": torch.randn(2, 18, 20, 20),
        "hok": torch.ones(2, 1, 20, 20),
        "clear": torch.ones(2, 1, 20, 20),
        "sun": torch.randn(2, 4),
        "F": torch.randn(2, 36, 20, 20),
        "fok": torch.ones(2, 1, 20, 20),
    }
    net = WorldNet(widths=(24, 48, 96))
    u, v = net.encode_branches(b)
    assert u.shape == (2, 96, 20, 20)
    assert v.shape == (2, 96, 20, 20)
    out, v2 = net(b, return_v=True)
    assert out[1].shape == (2, 6, 3, 20, 20)
    assert v2.shape == (2, 96, 20, 20)


def test_stage3_cli_end_to_end(tmp_path: Path):
    s0 = tmp_path / "shards"
    s0.mkdir()
    # 10 dev tiles separated by > 400 km + 1 IND locked tile (excluded) + 1 single-tile DEU (tests CORAL inconclusive guard)
    tiles = [
        ("w_USA_1.npz", "USA", 35.0, -110.0),
        ("w_USA_2.npz", "USA", 42.0, -98.0),
        ("w_USA_3.npz", "USA", 30.0, -85.0),
        ("w_CAN_1.npz", "CAN", 50.0, -115.0),
        ("w_CAN_2.npz", "CAN", 52.0, -95.0),
        ("w_BRA_1.npz", "BRA", -10.0, -55.0),
        ("w_BRA_2.npz", "BRA", -22.0, -45.0),
        ("w_JPN_1.npz", "JPN", 36.0, 138.0),
        ("w_JPN_2.npz", "JPN", 43.0, 142.0),
        ("w_DEU_1.npz", "DEU", 51.0, 10.0),  # only 1 tile -> inconclusive by min_tiles_per_region=2
        ("w_IND_1.npz", "IND", 11.5, 79.5),  # locked IND must be excluded
    ]
    for i, (fn, ctry, la, lo) in enumerate(tiles):
        _make_tile(s0 / fn, ctry, la, lo, n_dates=7, seed=10 + i)

    out_dir = tmp_path / "stage3_out"
    rc = kaggle_worldnet_main([
        "--tile-dirs", str(s0),
        "--out-dir", str(out_dir),
        "--stage3-gpu",
        "--step2-epochs", "1",
        "--step2-patience", "2",
        "--lgbm-estimators", "8",
        "--max-cqr-rows", "1000",
        "--cqr-epochs", "2",
        "--n-boot", "20",
        "--cpu-only",
    ])
    assert rc == 0

    res = json.loads((out_dir / "stage3_dev_results.json").read_text(encoding="utf-8"))
    models = {r["model"] for r in res["summary_table"]}
    assert {
        "season_only", "baseline", "narrow_24_48_96", "no_land_loss",
        "narrow_no_land", "narrow_no_land_coral", "lightgbm_toscale_reg",
        "mix_narrow", "mix_no_land", "mix_narrow_no_land", "mix_narrow_no_land_coral", "mix_two_nets",
    } <= models
    assert [v["name"] for v in build_stage3_variants(0.5)] == [
        "baseline", "narrow_24_48_96", "no_land_loss", "narrow_no_land", "narrow_no_land_coral"
    ]

    coral = res["coral_evaluation"]
    assert coral["thresholds"] == STAGE3_CORAL_THRESHOLDS
    # Single-tile DEU must trigger inconclusive=True
    assert "DEU" in coral["summary_by_gas"]["physical_NO2"]["inconclusive_regions"]
    assert coral["overall_adopt_coral"] is False

    cqr_methods = {r["method"] for r in res["cqr_coverage_table"]}
    assert cqr_methods == {"worldnet_logvar_uncal", "conformal_mix_early_cal", "split_cqr_quantilenet"}
    assert all(0.0 <= r["emp_coverage"] <= 1.0 for r in res["cqr_coverage_table"])

    probes = {r["probe"] for r in res["shortcut_probes"]}
    assert probes == {"total", "land_only", "no_past_images", "other_date", "blue_other_date", "other_place", "no_sun"}
    assert len(res["within_vs_cross_place"]) > 0
    assert {r["train_tile_fraction"] for r in res["train_tile_scaling_curve"]} == {0.25, 0.5, 0.75, 1.0}

    # Also verify lean `--scaled-gpu` mode (used once 300 places finish)
    out_scaled = tmp_path / "scaled300_out"
    rc_s = kaggle_worldnet_main([
        "--tile-dirs", str(s0),
        "--out-dir", str(out_scaled),
        "--scaled-gpu",
        "--step2-epochs", "1",
        "--step2-patience", "2",
        "--lgbm-estimators", "8",
        "--max-cqr-rows", "1000",
        "--cqr-epochs", "2",
        "--n-boot", "20",
        "--cpu-only",
    ])
    assert rc_s == 0
    s_res = json.loads((out_scaled / "scaled300_dev_results.json").read_text(encoding="utf-8"))
    assert s_res["mode"] == "scaled_300p_dev"
    assert {r["model"] for r in s_res["summary_table"]} == {
        "season_only", "narrow_no_land", "small_no_land", "lightgbm_toscale_reg",
        "mix_narrow_no_land", "mix_small_no_land", "mix_two_nets",
    }
    assert s_res["train_tile_scaling_curve"] == []

    # Verify Q12 audit exports (tiles.csv, sample_metadata.csv.gz, predictions_sample.csv.gz) & unseen-country guard
    import pandas as pd
    tiles_df = pd.read_csv(out_scaled / "tiles.csv")
    assert "w_IND_1" not in set(tiles_df["tile_id"])
    assert (tiles_df["status"] == "eligible_dev").all()
    assert set(tiles_df["cv_val_fold"]) == {0, 1, 2, 3, 4}

    samples_df = pd.read_csv(out_scaled / "sample_metadata.csv.gz")
    assert "crosses_2025_l120" in samples_df.columns
    assert "n_past_scenes" in samples_df.columns
    assert len(samples_df) == int((tiles_df["n_dev_scenes"]).sum())

    preds_df = pd.read_csv(out_scaled / "predictions_sample.csv.gz")
    assert len(preds_df) == s_res["audit_exports"]["n_prediction_rows_exported"]
    assert {"y_true_NO2_l0", "pred_narrow_no_land_NO2_l0", "pred_mix_narrow_no_land_CO_l30"} <= set(preds_df.columns)
    assert "IND" not in set(preds_df["country"])
