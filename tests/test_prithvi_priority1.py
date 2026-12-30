"""Unit tests for Roadmap Priority 1 (`Prithvi-EO-2.0` causal frame selection, embedding extraction, fold PCA + LightGBM)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from scripts.run_prithvi_priority1 import main as priority1_main
from tests.test_worldnet_model1 import _write_synthetic_w_npz
from worldnet.cv import build_fixed_dev_tile_kfolds
from worldnet.dataset import load_worldnet_dataset_from_tiles
from worldnet.prithvi_priority1 import (
    evaluate_prithvi_priority1_cv,
    extract_prithvi_grid_embeddings,
    select_causal_prithvi_frames,
)


class _DummyPrithvi(nn.Module):
    def __init__(self, embed_dim: int = 24, patch_size: int = 16):
        super().__init__()
        self.proj = nn.Conv3d(6, embed_dim, kernel_size=(1, patch_size, patch_size), stride=(1, patch_size, patch_size))

    def forward_features(self, x: torch.Tensor, temporal_coords=None, location_coords=None):
        assert temporal_coords is None and location_coords is None
        h = self.proj(x)  # (B, D, T, Hp, Wp)
        toks = h.permute(0, 2, 3, 4, 1).reshape(x.shape[0], -1, h.shape[1])
        cls = torch.zeros(x.shape[0], 1, h.shape[1], device=x.device, dtype=toks.dtype)
        return [torch.cat([cls, toks], dim=1)]


def test_causal_prithvi_frame_selection_no_future_leak():
    days = np.array([20210101, 20210401, 20210701, 20211001, 20220101, 20210501], dtype=np.int64)
    place = np.array([0, 0, 0, 0, 0, 1], dtype=np.int32)
    valid = np.array([True, False, True, True, True, True], dtype=bool)
    frames = select_causal_prithvi_frames(days, place, valid, num_frames=4, lookback_days=400)
    for i in range(len(days)):
        for j in frames[i]:
            assert place[j] == place[i]
            assert days[j] <= days[i]
        assert frames[i, -1] == i
        # Clear history should skip invalid index 1
        assert 1 not in frames[i][:-1]


def test_prithvi_priority1_end_to_end_with_mock_backbone(tmp_path: Path, monkeypatch):
    coords = [
        ("USA_A", "USA", 35.0, -95.0),
        ("USA_B", "USA", 41.0, -75.0),
        ("CAN_A", "CAN", 49.0, -120.0),
        ("BRA_A", "BRA", -23.5, -46.6),
        ("BRA_B", "BRA", -12.0, -38.5),
        ("DEU_A", "DEU", 51.0, 10.0),
        ("FRA_A", "FRA", 43.5, 2.0),
        ("ITA_A", "ITA", 41.9, 12.5),
        ("MAR_A", "MAR", 33.5, -7.5),
        ("JPN_A", "JPN", 35.7, 139.7),
    ]
    tdir = tmp_path / "shards"
    tdir.mkdir()
    for i, (tname, ctry, la, lo) in enumerate(coords):
        _write_synthetic_w_npz(tdir / f"w_{tname}.npz", ctry, la, lo, n_dates=6, seed=100 + i)
    _write_synthetic_w_npz(tdir / "w_IND_01.npz", "IND", 11.5, 79.5, n_dates=6, seed=200)

    def _fake_loader(repo_id: str, num_frames: int = 4, device: str = "cpu"):
        meta = {
            "repo_id": repo_id,
            "img_size": 64,
            "patch_size": 16,
            "embed_dim": 24,
            "mean": np.zeros(6, dtype=np.float32),
            "std": np.ones(6, dtype=np.float32) * 1000.0,
        }
        return _DummyPrithvi(embed_dim=24, patch_size=16).eval(), meta

    monkeypatch.setattr("scripts.run_prithvi_priority1.load_prithvi_backbone_hf", _fake_loader)
    out_dir = tmp_path / "p1_out"
    rc = priority1_main([
        "--tile-dirs", str(tdir),
        "--out-dir", str(out_dir),
        "--num-frames", "4",
        "--pca-components", "8",
        "--lgbm-estimators", "10",
        "--n-boot", "20",
        "--cpu-only",
        "--save-emb",
    ])
    assert rc == 0
    res = json.loads((out_dir / "priority1_prithvi_results.json").read_text(encoding="utf-8"))
    assert res["pca_components"] == 8
    assert res["raw_embed_dim"] == 24
    assert {r["gas"] for r in res["mean6_summary"]} == {"NO2", "SO2", "CO"}
    assert len(res["per_lead_table"]) == 18
    assert (out_dir / "prithvi_eo2_emb_20x20.npz").exists()
