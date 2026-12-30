"""Synthetic unit test for the Final One-Shot Locked India & Tamil Nadu evaluator."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch

from scripts.eval_locked_india import main as eval_locked_india_main
from worldnet.architecture import WorldNet
from worldnet.cv import build_fixed_dev_tile_kfolds
from worldnet.dataset import load_worldnet_dataset_from_tiles


def _make_tile(
    path: Path,
    country: str,
    kind: str,
    lat: float,
    lon: float,
    days: list[int],
    seed: int = 0,
) -> None:
    rng = np.random.default_rng(seed)
    n_dates = len(days)
    X = rng.integers(900, 3100, size=(n_dates, 18, 320, 320), dtype=np.uint16)
    scl = np.full((n_dates, 320, 320), 4, dtype=np.uint8)
    sig = rng.normal(0.0, 1.0, size=(n_dates, 1, 20, 20)).astype(np.float32)
    Y = np.zeros((n_dates, 6, 3, 20, 20), dtype=np.float32)
    for h in range(6):
        Y[:, h, 0] = (20.0 + 8.0 * sig[:, 0]) * 1e-6
        Y[:, h, 1] = (-15.0 + 6.0 * sig[:, 0]) * 1e-6
        Y[:, h, 2] = (32.0 + 3.0 * sig[:, 0]) * 1e-3
    sun = rng.uniform(35.0, 70.0, size=(n_dates,)).astype(np.float32)
    np.savez(path, X=X, scl=scl, Y=Y, day=np.array(days, np.int64), sun=sun, lat=lat, lon=lon, country=country, kind=kind)


def test_final_locked_india_eval_synthetic(tmp_path: Path):
    s_dev = tmp_path / "dev"
    s_ind = tmp_path / "ind"
    ckpt_dir = tmp_path / "ckpts"
    s_dev.mkdir()
    s_ind.mkdir()
    ckpt_dir.mkdir()

    dev_days = [20220210, 20220615, 20230120, 20230810, 20240205, 20240912]
    ind_days = [20230315, 20230920, 20240310, 20240925, 20250215, 20250820]  # includes >=2025 forward split!

    dev_tiles = [
        ("w_USA_1.npz", "USA", "plant", 35.0, -110.0),
        ("w_USA_2.npz", "USA", "other", 42.0, -98.0),
        ("w_CAN_1.npz", "CAN", "plant", 50.0, -115.0),
        ("w_CAN_2.npz", "CAN", "random", 52.0, -95.0),
        ("w_BRA_1.npz", "BRA", "plant", -10.0, -55.0),
        ("w_BRA_2.npz", "BRA", "other", -22.0, -45.0),
        ("w_JPN_1.npz", "JPN", "plant", 36.0, 138.0),
        ("w_JPN_2.npz", "JPN", "other", 43.0, 142.0),
    ]
    for i, (fn, c, k, la, lo) in enumerate(dev_tiles):
        _make_tile(s_dev / fn, c, k, la, lo, dev_days, seed=100 + i)

    ind_tiles = [
        ("w_TN_1.npz", "IND", "TN", 11.57, 79.45),
        ("w_TN_2.npz", "IND", "TN", 8.77, 78.14),
        ("w_IND_P1.npz", "IND", "plant", 22.3, 82.7),
    ]
    for i, (fn, c, k, la, lo) in enumerate(ind_tiles):
        _make_tile(s_ind / fn, c, k, la, lo, ind_days, seed=200 + i)

    (s_ind / "run_provenance.json").write_text(json.dumps({"commit": "a1242bb90ef", "shard_name": "locked_ind_0"}), encoding="utf-8")

    # Save 5 dummy frozen checkpoints for `narrow_no_land`
    torch.manual_seed(0)
    net = WorldNet(widths=(24, 48, 96))
    sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    for f in range(5):
        torch.save({"completed": True, "fold": f, "state_dict": sd}, ckpt_dir / f"narrow_no_land_fold{f}.pt")

    out_dir = tmp_path / "ind_eval_out"
    rc = eval_locked_india_main([
        "--tile-dirs", str(s_dev), str(s_ind),
        "--checkpoint-dirs", str(ckpt_dir),
        "--out-dir", str(out_dir),
        "--variant", "narrow_no_land",
        "--lgbm-estimators", "8",
        "--max-cqr-rows", "1000",
        "--cqr-epochs", "2",
        "--n-boot", "20",
        "--cpu-only",
    ])
    assert rc == 0

    res = json.loads((out_dir / "locked_india_results.json").read_text(encoding="utf-8"))
    assert res["n_dev_tiles"] == 8
    assert res["n_india_tiles"] == 3
    assert res["n_tn_tiles"] == 2
    assert res["min_dev_to_india_km"] >= 250.0
    subsets = {r["subset"] for r in res["summary_table"]}
    assert {"all_locked_india", "tamil_nadu", "india_non_tn", "india_pre_2025", "india_2025_2026_forward"} <= subsets
    assert len(res["cqr_coverage_table"]) > 0
    assert {r["method"] for r in res["cqr_coverage_table"]} == {
        "worldnet_logvar_uncal", "conformal_mix_dev_cal", "split_cqr_quantilenet"
    }
    assert len(res["shortcut_probes"]) > 0
