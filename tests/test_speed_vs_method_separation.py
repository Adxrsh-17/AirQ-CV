"""Tests verifying speed optimizations do not change method defaults, plus isolated method ablations."""
from __future__ import annotations

import numpy as np

from calibration import QuantileTrainerConfig
from domain_adapt import CORALConfig
from scripts.kaggle_train_eval import run_isolated_method_ablations
from shortcuts import GroupDROConfig
from shortcuts.benchmark import FEATURE_NAMES_S2_AUX


def test_speed_only_preserves_baseline_method_defaults():
    dro_cfg = GroupDROConfig()
    coral_cfg = CORALConfig()
    cqr_cfg = QuantileTrainerConfig()
    assert dro_cfg.use_amp is True
    assert coral_cfg.use_amp is True
    assert cqr_cfg.use_amp is True
    # Method defaults stay at baseline settings until explicitly ablated
    assert dro_cfg.batch_size == 64 and dro_cfg.early_stopping is False and dro_cfg.use_cosine_lr is False
    assert coral_cfg.batch_size == 64 and coral_cfg.early_stopping is False and coral_cfg.use_cosine_lr is False
    assert cqr_cfg.batch_size == 64 and cqr_cfg.early_stopping is False and cqr_cfg.use_cosine_lr is False


def test_isolated_method_ablations_report_before_and_after_per_change():
    rng = np.random.default_rng(11)
    n = 96
    X = rng.uniform(0.05, 0.35, size=(n, len(FEATURE_NAMES_S2_AUX))).astype(np.float32)
    X[:, 15:17] = rng.uniform(-1.0, 1.0, size=(n, 2))
    X[:, 17] = rng.uniform(-0.2, 0.2, size=(n, 1)).ravel()
    y0 = (5.0 * np.log(X[:, 0] / X[:, 1]) + rng.normal(0.0, 0.2, size=n)).astype(np.float32)
    Y = np.repeat(y0[:, None, None], 6, axis=1)
    Y = np.repeat(Y, 3, axis=2)

    days = np.tile(np.array([20230101, 20230401, 20230701, 20250501]), n // 4)
    tile_ids = np.repeat([f"t{i}" for i in range(8)], n // 8)
    countries = np.array(["SAU"] * 48 + ["USA"] * 24 + ["IND"] * 24)
    lat = np.array([24.9] * 48 + [33.0] * 24 + [11.5] * 24, dtype=np.float64)

    tr = np.zeros(n, dtype=bool)
    tr[:48] = True
    va = np.zeros(n, dtype=bool)
    va[48:72] = True
    te = np.zeros(n, dtype=bool)
    te[72:] = True

    res = run_isolated_method_ablations(
        X, Y, days, tile_ids, countries, lat, tr, va, te, list(FEATURE_NAMES_S2_AUX), epochs_nn=6, seed=0
    )
    expected_keys = {
        "early_stopping",
        "lr_schedule",
        "batch_size",
        "lgbm_trees",
        "cqr_i1_val_split",
        "plant_patch_cnn",
    }
    assert set(res.keys()) == expected_keys
    for k in expected_keys:
        assert "before" in res[k] and "after" in res[k]
    assert res["plant_patch_cnn"]["status"] == "blocked_pending_guide_approval"
    assert res["lgbm_trees"]["before"]["n_estimators"] == 120
    assert res["lgbm_trees"]["after"]["n_estimators"] == 160
