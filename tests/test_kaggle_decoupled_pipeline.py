"""Unit tests for the decoupled CPU sub-cell extractor & GPU trainer upgrades."""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import torch

from calibration import QuantileTrainerConfig, SplitCQRCalibrator
from domain_adapt import CORALConfig, CORALDomainAdapter
from plants.flicker_mining import PlantPatchCNN, predict_plant_scores, retrain_with_hard_examples
from scripts.extract_subcell_cache import build_pilot_cache_bundle, extract_subcells_from_tile_npz
from scripts.kaggle_train_eval import load_decoupled_cache
from shortcuts import GroupDROConfig, GroupDROTrainer
from shortcuts.benchmark import FEATURE_NAMES_S2_AUX


def _write_fake_tile(path: str, country: str, plant_mw: float = 0.0, n_t: int = 5) -> None:
    rng = np.random.default_rng(0 if country != "IND" else 1)
    X = rng.integers(500, 4000, size=(n_t, 15, 320, 320), dtype=np.uint16)
    scl = np.full((n_t, 320, 320), 4, dtype=np.uint8)
    # Include both negative and positive S5P values to check signed preservation
    Y = rng.normal(loc=0.0, scale=2e-5, size=(n_t, 6, 3, 20, 20)).astype(np.float32)
    P = np.zeros((20, 20), dtype=np.float32)
    if plant_mw > 0:
        P[4, 5] = plant_mw
    np.savez(
        path,
        X=X,
        scl=scl,
        Y=Y,
        P=P,
        day=np.array([20230101 + i * 100 for i in range(n_t)], dtype=np.int64),
        sun=np.full(n_t, 52.0, dtype=np.float32),
        lat=np.float64(25.0),
        lon=np.float64(45.0),
        country=np.array(country),
    )


def test_subcell_extractor_excludes_locked_ind_and_keeps_signed_s5p(tmp_path):
    raw = tmp_path / "raw"
    out = tmp_path / "cache"
    raw.mkdir()
    _write_fake_tile(str(raw / "w_T38QKM.npz"), "SAU", plant_mw=750.0)
    _write_fake_tile(str(raw / "w_T44PLV.npz"), "IND", plant_mw=600.0)

    sub, patch = extract_subcells_from_tile_npz(str(raw / "w_T38QKM.npz"))
    assert sub is not None and len(sub["X"]) == 5 * 400
    assert (sub["Y"] < 0).any()
    assert patch is not None and patch["patches"].shape[1:] == (15, 16, 16)

    manifest = build_pilot_cache_bundle(str(raw), str(out), exclude_countries=("IND",))
    assert manifest["n_kept_tiles"] == 1
    assert manifest["n_excluded_tiles"] == 1
    assert manifest["countries"] == ["SAU"]

    loaded = load_decoupled_cache(str(tmp_path / "work"), extra_dirs=(str(out),))
    assert loaded is not None
    assert "IND" not in set(loaded["countries"])
    assert loaded["patch_npz"] is not None
    assert loaded["plume_npz"] is not None


def test_trainers_cosine_lr_val_early_stop_and_343m_patch_cnn():
    rng = np.random.default_rng(7)
    X = rng.uniform(0.05, 0.4, size=(96, len(FEATURE_NAMES_S2_AUX))).astype(np.float32)
    X[:, 15:17] = rng.uniform(-1.0, 1.0, size=(96, 2))
    X[:, 17] = rng.uniform(-0.3, 0.3, size=96)
    y = rng.normal(10.0, 2.0, size=96).astype(np.float32)
    g = rng.integers(0, 3, size=96)

    dro = GroupDROTrainer(GroupDROConfig(epochs=20, eval_interval=5, patience=10, batch_size=32)).fit(
        X[:72], y[:72], FEATURE_NAMES_S2_AUX, g[:72], X_val=X[72:], y_val=y[72:]
    )
    assert dro.predict(X[72:]).shape == (24,)

    coral = CORALDomainAdapter(CORALConfig(epochs=20, eval_interval=5, patience=10, batch_size=32)).fit(
        X[:64], y[:64], X[64:80], FEATURE_NAMES_S2_AUX, X_val_sup=X[80:], y_val_sup=y[80:]
    )
    assert coral.predict(X[80:]).shape == (16,)

    Y_mh = rng.normal(10.0, 2.0, size=(96, 6)).astype(np.float32)
    tiles = np.array([f"t{i % 6}" for i in range(96)])
    cqr = SplitCQRCalibrator(QuantileTrainerConfig(epochs=15, eval_interval=5, patience=10, batch_size=32)).fit(
        X, Y_mh, FEATURE_NAMES_S2_AUX, tiles, cal_frac=0.33
    )
    iv = cqr.predict_interval(X[:10], horizon_idx=0, nominal_coverage=0.80)
    assert np.all(iv.q_hi >= iv.q_lo)

    patches = rng.normal(0.0, 1.0, size=(24, 15, 16, 16)).astype(np.float32)
    yp = np.array([1] * 6 + [0] * 18, dtype=np.int64)
    cnn = PlantPatchCNN(15, hidden=8)
    retrain_with_hard_examples(cnn, patches, yp, epochs=4, batch_size=12, use_amp=False)
    probs = predict_plant_scores(cnn, patches)
    assert probs.shape == (24,) and np.all((probs >= 0.0) & (probs <= 1.0))


def test_make_world_no_push_pilot_compiles(tmp_path):
    res = subprocess.run(
        [
            sys.executable,
            "LandUse/scripts/make_world.py",
            "--mode",
            "pilot",
            "--owner",
            "adarshpradeep17",
            "--limit",
            "100",
            "--exclude-countries",
            "IND",
            "--no-push",
            "--out-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert os.path.isfile(str(tmp_path / "pilot" / "world.py"))
