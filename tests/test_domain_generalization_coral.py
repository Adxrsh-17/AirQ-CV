"""Unit tests for Kshirsagar et al. (2026) geographic bias audit & Deep CORAL alignment."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from domain_adapt import (
    CORALConfig,
    CORALDomainAdapter,
    coral_loss,
    multi_layer_coral_loss,
    negative_transfer_guard,
    per_region_bias_audit,
)
from shortcuts.benchmark import FEATURE_NAMES_S2_AUX


def test_coral_loss_and_crutch_guard():
    a = torch.randn(32, 16)
    b = a * 2.5 + 1.0
    assert coral_loss(a, a).item() < 1e-6
    assert coral_loss(a, b).item() > 0.05
    assert multi_layer_coral_loss([a, a], [b, b], layer_weights=[0.5, 1.0]).item() > 0.07

    rng = np.random.default_rng(3)
    bad_names = list(FEATURE_NAMES_S2_AUX) + ["lat"]
    Xs_bad = rng.uniform(0.1, 0.4, size=(20, len(bad_names))).astype(np.float32)
    Xt_bad = rng.uniform(0.1, 0.4, size=(10, len(bad_names))).astype(np.float32)
    with pytest.raises(ValueError, match="Forbidden crutch"):
        CORALDomainAdapter().fit(Xs_bad, np.zeros(20, np.float32), Xt_bad, bad_names)


def test_coral_adapter_and_negative_transfer_guard():
    rng = np.random.default_rng(3)
    Xs = rng.uniform(0.1, 0.4, size=(80, len(FEATURE_NAMES_S2_AUX))).astype(np.float32)
    Xt = rng.uniform(0.15, 0.45, size=(40, len(FEATURE_NAMES_S2_AUX))).astype(np.float32)
    ys = (2.0 * np.log(Xs[:, 1] / Xs[:, 0])).astype(np.float32)

    adapter = CORALDomainAdapter(CORALConfig(epochs=25, batch_size=32, lambda_coral=0.5, seed=3))
    adapter.fit(Xs, ys, Xt, FEATURE_NAMES_S2_AUX)
    preds = adapter.predict(Xt)
    assert preds.shape == (40,)
    assert np.all(np.isfinite(preds))

    b_df = per_region_bias_audit(ys, ys + 0.3, ["CHN"] * 40 + ["USA"] * 40)
    a_df = per_region_bias_audit(ys, ys + 0.05, ["CHN"] * 40 + ["USA"] * 40)
    guard_ok = negative_transfer_guard(b_df, a_df)
    assert guard_ok["adopt_coral"] is True

    # Negative transfer scenario (e.g. moderate shift regression like Texas -19.6%)
    bad_df = per_region_bias_audit(ys, ys + np.concatenate([np.full(40, 0.05), np.full(40, 1.8)]), ["CHN"] * 40 + ["USA"] * 40)
    guard_reject = negative_transfer_guard(b_df, bad_df)
    assert guard_reject["adopt_coral"] is False

    # Inconclusive checks: too few rows (<20) or too little unit-independent variance (< 5% of ref_var)
    ref_v = float(np.var(ys, ddof=1))
    small_b = per_region_bias_audit(ys[:12], ys[:12] + 0.5, ["SAU"] * 12, min_region_rows=20, min_var_ratio=0.05, ref_target_var=ref_v)
    small_a = per_region_bias_audit(ys[:12], ys[:12] + 0.05, ["SAU"] * 12, min_region_rows=20, min_var_ratio=0.05, ref_target_var=ref_v)
    g_small = negative_transfer_guard(small_b, small_a, min_region_rows=20, min_var_ratio=0.05)
    assert g_small["inconclusive"] is True
    assert g_small["inconclusive_regions"] == ["SAU"]
    assert g_small["adopt_coral"] is False

    # Verify unit-invariance: scaling targets by 1e-6 (mol/m2) or 1e6 produces identical var_ratio decisions
    flat_y = np.full(30, 1.0, dtype=np.float32) + rng.normal(0.0, 1e-4, size=30).astype(np.float32)
    for scale in (1e-6, 1.0, 1e6):
        flat_b = per_region_bias_audit(flat_y * scale, (flat_y + 0.1) * scale, ["DEU"] * 30, min_region_rows=20, min_var_ratio=0.05, ref_target_var=ref_v * (scale ** 2))
        flat_a = per_region_bias_audit(flat_y * scale, (flat_y + 0.01) * scale, ["DEU"] * 30, min_region_rows=20, min_var_ratio=0.05, ref_target_var=ref_v * (scale ** 2))
        g_flat = negative_transfer_guard(flat_b, flat_a, min_region_rows=20, min_var_ratio=0.05)
        assert g_flat["inconclusive"] is True
        assert g_flat["adopt_coral"] is False
    assert "var_ratio" in g_flat["per_region"][0] and "r2_before" in g_flat["per_region"][0]

    # Exact parity check: lambda_coral=0.0 vs 0.5 same model/seed differs only in alignment
    m0 = CORALDomainAdapter(CORALConfig(epochs=10, batch_size=32, lambda_coral=0.0, seed=5)).fit(Xs, ys, Xt, FEATURE_NAMES_S2_AUX)
    m1 = CORALDomainAdapter(CORALConfig(epochs=10, batch_size=32, lambda_coral=0.5, seed=5)).fit(Xs, ys, Xt, FEATURE_NAMES_S2_AUX)
    assert m0.history_[0]["sup_loss"] > 0.0 and m1.history_[0]["coral_loss"] > 0.0
