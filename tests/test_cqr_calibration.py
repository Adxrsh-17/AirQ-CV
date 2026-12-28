"""Unit tests for Romano et al. (2019) Split Conformalized Quantile Regression (CQR)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from calibration import (
    MultiHorizonQuantileNet,
    QuantileTrainerConfig,
    SplitCQRCalibrator,
    evaluate_coverage_with_bootstrap,
    pinball_loss,
)
from shortcuts.benchmark import FEATURE_NAMES_S2_AUX


def test_pinball_loss_and_monotone_quantiles():
    net = MultiHorizonQuantileNet(in_dim=8, n_horizons=6)
    x = torch.randn(10, 8)
    q = net(x)
    assert q.shape == (10, 6, 5)
    # Non-crossing guarantee: q_0 <= q_1 <= q_2 <= q_3 <= q_4
    assert torch.all(q[..., :-1] <= q[..., 1:] + 1e-6)
    loss = pinball_loss(torch.randn(10, 6), q, (0.025, 0.10, 0.50, 0.90, 0.975))
    assert torch.isfinite(loss) and loss.item() > 0


def test_split_cqr_rejects_crutches_and_calibrates_80_and_95():
    rng = np.random.default_rng(4)
    n_tiles, per_tile = 16, 20
    n = n_tiles * per_tile
    X = rng.uniform(0.1, 0.4, size=(n, len(FEATURE_NAMES_S2_AUX))).astype(np.float32)
    tiles = np.repeat([f"T{i}" for i in range(n_tiles)], per_tile)
    sig = np.log(X[:, 1] / X[:, 0])
    scale = 0.25 + 1.2 * np.abs(X[:, 2] - 0.25)
    Y = np.column_stack([2.0 * sig + scale * rng.normal(size=n) for _ in range(3)]).astype(np.float32)

    bad_names = list(FEATURE_NAMES_S2_AUX) + ["lon"]
    with pytest.raises(ValueError, match="Forbidden crutch"):
        SplitCQRCalibrator().fit(np.hstack([X, np.zeros((n, 1), np.float32)]), Y, bad_names, tiles)

    tr_m = np.isin(tiles, [f"T{i}" for i in range(12)])
    te_m = ~tr_m
    cal = SplitCQRCalibrator(QuantileTrainerConfig(epochs=45, batch_size=64, horizons=(0, 30, 120), seed=4))
    cal.fit(X[tr_m], Y[tr_m], FEATURE_NAMES_S2_AUX, tile_ids_dev=tiles[tr_m], cal_frac=0.33)

    iv80 = cal.predict_interval(X[te_m], horizon_idx=0, nominal_coverage=0.80)
    iv95 = cal.predict_interval(X[te_m], horizon_idx=0, nominal_coverage=0.95)
    iv80_asym = cal.predict_interval(X[te_m], horizon_idx=0, nominal_coverage=0.80, asymmetric=True)

    assert np.all(iv80.q_lo <= iv80.q_hi)
    assert np.all(iv95.q_lo <= iv95.q_hi)
    assert np.all(iv80_asym.q_lo <= iv80_asym.q_hi)
    # 95% intervals must be at least as wide as 80% intervals on average
    assert float(np.mean(iv95.q_hi - iv95.q_lo)) >= float(np.mean(iv80.q_hi - iv80.q_lo))

    cov80 = evaluate_coverage_with_bootstrap(Y[te_m, 0], iv80.q_lo, iv80.q_hi, tiles[te_m], nominal=0.80, tol=0.15)
    cov95 = evaluate_coverage_with_bootstrap(Y[te_m, 0], iv95.q_lo, iv95.q_hi, tiles[te_m], nominal=0.95, tol=0.10)
    assert 0.65 <= cov80["empirical_coverage"] <= 0.95
    assert 0.85 <= cov95["empirical_coverage"] <= 1.0
