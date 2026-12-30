"""Unit tests for Priority 2 + Priority 3 (`DualBranchPrithviWorldNet` + DANN + Deep CORAL)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from scripts.run_prithvi_dual_branch import main as p2_p3_main
from tests.test_worldnet_model1 import _write_synthetic_w_npz
from worldnet.dataset import load_worldnet_dataset_from_tiles


def test_dual_branch_prithvi_dann_coral_smoke(tmp_path: Path):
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
        _write_synthetic_w_npz(tdir / f"w_{tname}.npz", ctry, la, lo, n_dates=6, seed=300 + i)
    _write_synthetic_w_npz(tdir / "w_IND_01.npz", "IND", 11.5, 79.5, n_dates=6, seed=400)

    ds = load_worldnet_dataset_from_tiles([str(tdir)], exclude_countries=("IND",))
    rng = np.random.default_rng(7)
    emb = rng.normal(0.0, 0.5, size=(len(ds["X"]), 32, 20, 20)).astype(np.float16)
    emb_p = tmp_path / "emb.npz"
    np.savez(emb_p, emb=emb, tile_ids=ds["tile_ids"], days=ds["days"])

    out_dir = tmp_path / "p2_out"
    rc = p2_p3_main([
        "--tile-dirs", str(tdir),
        "--emb-npz", str(emb_p),
        "--out-dir", str(out_dir),
        "--epochs", "1",
        "--n-boot", "20",
        "--cpu-only",
    ])
    assert rc == 0
    res = json.loads((out_dir / "priority2_3_results.json").read_text(encoding="utf-8"))
    assert {r["gas"] for r in res["mean6_summary"]} == {"NO2", "SO2", "CO"}
    assert len(res["per_lead_table"]) == 18
    assert len(res["fold_epochs"]) == 5
