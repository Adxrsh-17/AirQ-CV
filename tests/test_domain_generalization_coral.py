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
