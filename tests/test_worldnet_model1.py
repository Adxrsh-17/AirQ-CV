"""Unit & end-to-end smoke tests for WorldNet Model 1 (`S2-only`, `--dev-only`)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest
import torch

from scripts.kaggle_worldnet_dev import main as kaggle_worldnet_main
from worldnet.architecture import (
    LARGE_WIDTHS,
    SMALL_WIDTHS,
    WorldNet,
    from_scale,
    to_scale,
    worldnet_loss,
)
from worldnet.dataset import (
    _block_mean_and_spread,
    _causal_fine_detail_from_320,
    build_batch,
    causal_history,
    compute_train_stats,
    load_worldnet_dataset_from_tiles,
)
from worldnet.train_dev import build_dev_only_splits


def _write_synthetic_w_npz(
    path: Path,
    country: str,
    lat: float,
    lon: float,
    n_dates: int = 8,
    seed: int = 0,
) -> None:
    rng = np.random.default_rng(seed)
    days = np.array([20230101 + 100 * (i % 12) + 5 for i in range(n_dates)], dtype=np.int64)
    days = np.sort(np.array([20220115, 20220310, 20220620, 20220915, 20230110, 20230412, 20230718, 20231020, 20240205, 20240515][:n_dates], dtype=np.int64))
    X = rng.integers(800, 3200, size=(n_dates, 18, 320, 320), dtype=np.uint16)
    scl = np.full((n_dates, 320, 320), 4, dtype=np.uint8)
    # Inject a weak spatial signal in band 0/12 correlated with NO2, and red/SWIR gradient with CO
    signal = rng.normal(0.0, 1.0, size=(n_dates, 1, 20, 20)).astype(np.float32)
    Y = np.zeros((n_dates, 6, 3, 20, 20), dtype=np.float32)
    for h in range(6):
        Y[:, h, 0] = (20.0 + 8.0 * signal[:, 0]) * 1e-6  # NO2 umol/m2
        Y[:, h, 1] = (-15.0 + 6.0 * signal[:, 0]) * 1e-6  # signed SO2 (negative clean air included!)
        Y[:, h, 2] = (32.0 + 3.0 * signal[:, 0]) * 1e-3  # CO mmol/m2
    sun = rng.uniform(35.0, 70.0, size=(n_dates,)).astype(np.float32)
    tiers = np.array([10 if i < 2 else (30 if i < 5 else 60) for i in range(n_dates)], dtype=np.int16)
    np.savez(path, X=X, scl=scl, Y=Y, day=days, sun=sun, lat=lat, lon=lon, country=country, curve_tier=tiers)


def test_to_scale_from_scale_roundtrip_and_signed_so2():
    y_phys = np.array([[[[50.0, -40.0, 35.5], [0.0, 120.0, 25.0]]]], dtype=np.float64)[0]  # (1, 2, 3)
    y_scaled = to_scale(y_phys, lib=np)
    y_back = from_scale(y_scaled)
    assert np.allclose(y_phys, y_back, atol=1e-5)
    assert y_back[0, 0, 1] == pytest.approx(-40.0)


def test_worldnet_forward_and_loss_gradients():
    torch.manual_seed(0)
    B = 2
    b = {
        "x": torch.randn(B, 18, 80, 80),
        "m": torch.ones(B, 1, 80, 80),
        "cell": torch.randn(B, 18, 20, 20),
        "S": torch.randn(B, 18, 20, 20),
        "Hm": torch.randn(B, 18, 20, 20),
        "Hs": torch.randn(B, 18, 20, 20),
        "Hd": torch.randn(B, 18, 20, 20),
        "hok": torch.ones(B, 1, 20, 20),
        "clear": torch.ones(B, 1, 20, 20),
        "sun": torch.randn(B, 4),
        "F": torch.randn(B, 36, 20, 20),
        "fok": torch.ones(B, 1, 20, 20),
        "wt": torch.ones(B, 1, 20, 20),
    }
    st = {
        "lo": torch.full((1, 6, 3, 1, 1), -12.0),
        "hi": torch.full((1, 6, 3, 1, 1), 12.0),
        "ym": torch.zeros(1, 6, 3, 1, 1),
        "ys": torch.ones(1, 6, 3, 1, 1),
    }
    net_l = WorldNet(widths=LARGE_WIDTHS)
    net_s = WorldNet(widths=SMALL_WIDTHS)
    assert sum(p.numel() for p in net_l.parameters()) > sum(p.numel() for p in net_s.parameters())

    out = net_l(b)
    assert [t.shape for t in out] == [(B, 6, 3, 20, 20)] * 3
    y_t = torch.randn(B, 6, 3, 20, 20)
    loss, tmse = worldnet_loss(out, y_t, b, st)
    assert torch.isfinite(loss) and torch.isfinite(tmse)
    loss.backward()
    assert any(p.grad is not None for p in net_l.parameters())


def test_causal_history_and_valid_fraction_masking():
    dates = np.array(["2022-01-01", "2022-02-01", "2022-03-01", "2022-04-01", "2022-05-01"], dtype="datetime64[D]")
    L = np.ones((5, 18, 20, 20), dtype=np.float32) * -2.0
    use = np.ones(5, dtype=bool)
    med1, sd1, npast1 = causal_history(L, dates, use, days_window=1095, least=3)
    assert npast1[3] == 3 and np.all(np.isnan(med1[:3]))

    # Mutate strictly future date index 4 -> history at index 3 must NOT change
    L_fut = L.copy()
    L_fut[4] = 9.0
    med2, _, _ = causal_history(L_fut, dates, use, days_window=1095, least=3)
    assert np.allclose(med1[3], med2[3], equal_nan=True)

    # Check 0.50 cell clear masking in _block_mean_and_spread
    X320 = np.full((1, 18, 320, 320), 1500, dtype=np.uint16)
    scl320 = np.full((1, 320, 320), 4, dtype=np.uint8)
    scl320[0, :16, :10] = 9  # cell (0,0) has 16*6 = 96 valid px (< 128 = 50% of 256)
    _, _, C20 = _block_mean_and_spread(X320, scl320, min_cell_valid_frac=0.50)
    assert C20[0, 0, 0] == 0
    assert C20[0, 0, 1] == 16


def test_dev_only_runner_end_to_end_excludes_ind_and_unseen(tmp_path: Path):
    tile_dir = tmp_path / "shards"
    tile_dir.mkdir(parents=True)
    # Train countries (away from validation/locked buffers)
    _write_synthetic_w_npz(tile_dir / "w_USA_01.npz", "USA", 35.0, -95.0, n_dates=8, seed=1)
    _write_synthetic_w_npz(tile_dir / "w_DEU_01.npz", "DEU", 51.0, 10.0, n_dates=8, seed=2)
    _write_synthetic_w_npz(tile_dir / "w_FRA_01.npz", "FRA", 48.0, 2.0, n_dates=8, seed=3)
    # Validation countries (FIXED_VAL_COUNTRIES)
    _write_synthetic_w_npz(tile_dir / "w_ITA_01.npz", "ITA", 41.9, 12.5, n_dates=8, seed=4)
    _write_synthetic_w_npz(tile_dir / "w_BRA_01.npz", "BRA", -23.5, -46.6, n_dates=8, seed=5)
    # Held-out / Locked countries (MUST NEVER appear in val)
    _write_synthetic_w_npz(tile_dir / "w_IND_01.npz", "IND", 11.5, 79.5, n_dates=8, seed=6)
    _write_synthetic_w_npz(tile_dir / "w_AUS_01.npz", "AUS", -33.8, 151.2, n_dates=8, seed=7)

    out_dir = tmp_path / "out"
    rc = kaggle_worldnet_main([
        "--tile-dirs", str(tile_dir),
        "--out-dir", str(out_dir),
        "--epochs", "2",
        "--batch-size", "4",
        "--lgbm-estimators", "15",
        "--n-boot", "40",
        "--dev-only",
        "--cpu-only",
        "--run-curve",
    ])
    assert rc == 0

    res_path = out_dir / "dev_only_worldnet_results.json"
    assert res_path.exists()
    res = json.loads(res_path.read_text(encoding="utf-8"))
    assert res["ind_excluded"] is True
    assert res["s5p_input_used"] is False
    assert set(res["val_countries_actual"]) == {"BRA", "ITA"}
    assert "IND" not in res["val_countries_actual"]
    assert "AUS" not in res["val_countries_actual"]
    models_seen = {r["model"] for r in res["metrics_table"]}
    assert models_seen == {"season_only", "lightgbm", "worldnet_large", "worldnet_small", "worldnet_avg", "model1_mix"}
    assert set(res["probes_worldnet_large_lead0_r2"].keys()) == {
        "total", "land_only", "no_past", "other_date", "blue_other_date", "other_place", "no_sun"
    }
    assert res["learning_curve_10_30_60"] is not None
    # Verify SO2 negative share is preserved (non-zero negative share)
    assert res["so2_val_label_stats"]["negative_share"] > 0.0

    # Injecting IND explicitly must raise inside build_dev_only_splits
    ds_with_ind = load_worldnet_dataset_from_tiles([str(tile_dir)], exclude_countries=())
    with pytest.raises(RuntimeError, match="IND tiles detected"):
        build_dev_only_splits(ds_with_ind)
