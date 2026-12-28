"""Unit & benchmark tests for Steinmann et al. (2024) shortcut detection, env splitting, and Group DRO."""
from __future__ import annotations

import numpy as np
import pytest

from shortcuts import (
    GroupDROConfig,
    GroupDROTrainer,
    SimplicityBiasProbe,
    assign_environment_groups,
    brightness_jitter_sensitivity,
    compute_shortcut_sample_weights,
    compute_surface_albedo_proxy,
    run_perturbation_suite,
)
from shortcuts.benchmark import FEATURE_NAMES_S2_AUX, run_shortcut_experiment


def test_crutch_features_strictly_rejected():
    bad_names = list(FEATURE_NAMES_S2_AUX) + ["lat", "s5p_no2_hist"]
    X = np.ones((12, len(bad_names)), dtype=np.float32) * 0.2
    y = np.zeros(12, dtype=np.float32)
    g = np.zeros(12, dtype=np.int64)

    with pytest.raises(ValueError, match="Forbidden crutch"):
        compute_surface_albedo_proxy(X, bad_names)
    with pytest.raises(ValueError, match="Forbidden crutch"):
        SimplicityBiasProbe().fit(X, y, bad_names)
    with pytest.raises(ValueError, match="Forbidden crutch"):
        GroupDROTrainer(GroupDROConfig(epochs=2)).fit(X, y, bad_names, g)


def test_environment_groups_and_conflict_reweighting():
    countries = ["CHN", "CHN", "CHN", "BRA", "BRA", "IND"]
    albedo = [0.10, 0.25, 0.40, 0.12, 0.35, 0.20]
    lat = [35.0, 36.0, 37.0, -10.0, -25.0, 12.0]
    gids, gnames = assign_environment_groups(countries, albedo, lat=lat, albedo_bins=2)
    assert len(gids) == len(countries)
    assert len(gnames) >= 3

    residuals = np.array([0.1, 0.1, 0.1, 2.0, 0.2, 2.5], dtype=np.float32)
    w = compute_shortcut_sample_weights(gids, shortcut_abs_residuals=residuals, group_power=0.5, conflict_boost=1.5)
    assert np.isclose(w.mean(), 1.0, atol=1e-4)
    assert w[3] > w[0]  # minority/conflict sample receives higher weight than majority low-residual row


def test_perturbation_suite_and_simplicity_probe_detect_shortcuts():
    rng = np.random.default_rng(7)
    N = 120
    # Model uses only season/albedo proxy, zero weight on blue absorption ratio
    X = rng.uniform(0.08, 0.35, size=(N, len(FEATURE_NAMES_S2_AUX))).astype(np.float32)
    X[:, -3:] = rng.normal(0.0, 0.7, size=(N, 3)).astype(np.float32)
    y_true = 1.5 * np.log(np.maximum(X[:, 1] / X[:, 0], 0.1)) + 0.4 * X[:, 15] + 0.05 * rng.normal(size=N)

    def shortcut_only_model(Z: np.ndarray) -> np.ndarray:
        return (0.4 * Z[:, 15] + 0.3 * Z[:, 3]).astype(np.float32)

    probe = SimplicityBiasProbe(alpha=1.0).fit(X, y_true, FEATURE_NAMES_S2_AUX)
    audit = probe.audit(X, y_true, shortcut_only_model(X))
    assert audit["shortcut_dominated"] is True

    tiles = np.repeat(["T0", "T1", "T2", "T3"], N // 4)
    days = np.tile(np.arange(20240101, 20240101 + N // 4), 4)
    df_p = run_perturbation_suite(
        shortcut_only_model, X, y_true, FEATURE_NAMES_S2_AUX, tile_ids=tiles, days=days, seed=7
    )
    blue_row = df_p[df_p["probe"] == "permute_blue_bands"].iloc[0]
    assert abs(blue_row["delta_R2_vs_intact"]) < 1e-6  # blind to blue bands!


def test_group_dro_mitigates_spurious_shortcut_on_locked_india_split():
    res = run_shortcut_experiment(seed=0, epochs=120)
    r2_scores = res["locked_ind_r2"]
    df = res["metrics_table"]
    ind_df = df[df["region"] == "locked_IND"].set_index("model")

    # Group DRO + Sample Reweighting must beat SeasonOnly on 95% tile-block bootstrap CI
    assert bool(ind_df.loc["spectral_group_dro", "beats_season_95ci"]) is True
    # Group DRO must substantially outperform shortcut-dominated ERM on locked IND test
    assert r2_scores["spectral_group_dro"] > r2_scores["spectral_erm"] + 0.25
    assert r2_scores["spectral_group_dro"] > 0.50

    # Verify brightness jitter sensitivity drops after mitigation (whac-a-mole check)
    assert res["brightness_jitter_after"]["max_rms_shift"] < res["brightness_jitter_before"]["max_rms_shift"]

    # Verify post-mitigation model genuinely uses S2 & blue bands (scrambling hurts R2 strongly)
    p_after = res["perturb_after_group_dro"].set_index("probe")
    assert p_after.loc["permute_s2_all", "delta_R2_vs_intact"] < -0.50
    assert p_after.loc["permute_blue_bands", "delta_R2_vs_intact"] < -0.30
