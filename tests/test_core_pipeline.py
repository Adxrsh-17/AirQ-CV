"""Core unit and smoke tests for AirQ-CV Stage A/B modules, evaluation metrics, and dashboard."""
import inspect
import numpy as np
import torch

from dataset import S5PNorm, fit_harmonic_clim, holdout_mask, s2_indices
from dcnet import DCNet, HORIZONS_DAYS, count_params, dcnet_loss
from evaluate import blob_stats, block_bootstrap, masked_ssim, summarise_blobs
from app import DualClockInferenceEngine, build_app, render_dashboard


def test_s2_indices_finite_and_bounded():
    bands = np.random.default_rng(0).uniform(0.01, 0.5, size=(12, 32, 32)).astype(np.float32)
    bands[:, :4, :4] = 0.0
    idx = s2_indices(bands)
    assert idx.shape == (5, 32, 32)
    assert np.all(np.isfinite(idx))
    assert np.all((idx >= -1.0) & (idx <= 1.0))


def test_s5p_norm_roundtrip():
    rng = np.random.default_rng(1)
    val = rng.uniform(1e-6, 1e-4, size=(10, 3, 8, 8)).astype(np.float32)
    msk = (rng.random((10, 3, 8, 8)) > 0.2).astype(np.uint8)
    norm = S5PNorm().fit(val, msk, np.arange(8))
    z = norm.fwd(val[:, 0], 0)
    rec = norm.inv(z, 0)
    assert np.allclose(val[:, 0], rec, rtol=1e-4, atol=1e-9)
    restored = S5PNorm.from_state(norm.state())
    assert np.allclose(restored.fwd(val[:, 1], 1), norm.fwd(val[:, 1], 1))


def test_harmonic_climatology_and_holdout():
    rng = np.random.default_rng(2)
    z = rng.normal(0.0, 1.0, size=(24, 2, 16, 16)).astype(np.float32)
    m = (rng.random((24, 2, 16, 16)) > 0.1).astype(np.float32)
    doy = np.linspace(1, 360, 24)
    beta = fit_harmonic_clim(z, m, doy, ridge=2.0)
    assert beta.shape == (2, 7, 16, 16)
    assert np.all(np.isfinite(beta))

    hold = holdout_mask(32, 32, block=8, frac=0.2, seed=0)
    assert hold.shape == (32, 32)
    assert 0.05 <= hold.mean() <= 0.45


def test_dcnet_forward_noncrossing_quantiles_and_loss():
    model = DCNet(
        n_poll=3, horizons=HORIZONS_DAYS, L=12, n_wx=8, s2_ch=38, s2_ratio=8,
        use_s2=True, use_prior=True, use_weather=True, dim=160, n_tau=4, p=0.1,
    )
    assert count_params(model) == 3_076_935
    H5, W5 = 16, 16
    batch = {
        "fast_a": torch.randn(2, 12, 3, H5, W5),
        "fast_m": torch.ones(2, 12, 3, H5, W5),
        "long_a": torch.randn(2, 12, 3, H5, W5),
        "long_m": torch.ones(2, 12, 3, H5, W5),
        "last_a": torch.randn(2, 3, H5, W5),
        "has": torch.ones(2, 3, H5, W5),
        "age": torch.zeros(2, 3, H5, W5),
        "s2": torch.randn(2, 38, H5 * 8, W5 * 8),
        "prior": torch.randn(2, 4, H5, W5),
        "clim_tgt": torch.randn(2, 6, 3, H5, W5),
        "crop": torch.tensor([[0, 0, H5, W5], [0, 0, H5, W5]], dtype=torch.int64),
        "doy_tgt": torch.tensor([[10., 15., 20., 35., 65., 125.], [10., 15., 20., 35., 65., 125.]]),
        "doy_org_sc": torch.tensor([[0.5, 0.866], [0.5, 0.866]]),
        "wx": torch.randn(2, 96),
        "y": torch.randn(2, 6, 3, H5, W5),
        "ym": torch.ones(2, 6, 3, H5, W5),
        "hold": torch.zeros(2, 1, H5, W5),
        "thr_tgt": torch.ones(2, 6, 3),
        "ev": torch.zeros(2, 6, H5, W5),
    }
    out = model(batch)
    assert out["q50"].shape == (2, 6, 3, H5, W5)
    assert torch.all(out["q10"] < out["q50"])
    assert torch.all(out["q50"] < out["q90"])
    loss = dcnet_loss(out, batch, so2_pos=2)
    assert torch.isfinite(loss) and loss.item() > 0


def test_evaluate_metrics_and_default_px_km():
    import evaluate
    sig = inspect.signature(evaluate.main)
    assert sig is not None
    # Verify default px_km in argparse matches 5.0 km export grid
    src = inspect.getsource(evaluate.main)
    assert 'default=5.0' in src

    obs = np.zeros((20, 20), dtype=np.float32)
    pred = np.zeros((20, 20), dtype=np.float32)
    obs[4:8, 4:8] = 5.0
    pred[4:8, 4:8] = 4.5
    valid = np.ones((20, 20), dtype=bool)
    ssim = masked_ssim(obs, pred, valid, rng=5.0)
    assert np.isfinite(ssim) and ssim > 0.8
    blobs = summarise_blobs(blob_stats(obs, pred, valid, thr=1.0, px_km=5.0))
    assert blobs["blob_F1"] == 1.0
    assert blobs["centroid_err_km"] == 0.0

    lo, hi = block_bootstrap(np.ones(24), np.full(24, 2.0), block=6, n=50, seed=0)
    assert abs(lo - 0.5) < 1e-6 and abs(hi - 0.5) < 1e-6


def test_app_explicit_simulation_flag_when_missing_ckpt(tmp_path):
    engine = DualClockInferenceEngine(
        ckpt_path=str(tmp_path / "missing.pt"),
        cache_dir=str(tmp_path / "missing_cache"),
    )
    assert engine.is_live is False
    img, md, badge = render_dashboard(
        engine,
        "Validation (2024 Held-Out Year)",
        0,
        "+5 days (Step #1)",
        "NO2",
        "Full State (Tamil Nadu 123x95)",
        True,
        True,
        True,
        "viridis",
    )
    assert img is not None
    assert "SIMULATED DEMO" in badge
    assert "Simulation Mode Active" in md
    demo = build_app(str(tmp_path / "missing.pt"), str(tmp_path / "missing_cache"))
    assert demo is not None
