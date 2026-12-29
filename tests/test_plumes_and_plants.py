"""Unit tests for Funk et al. (2001) Clustered CMFsat plumes and Jin et al. (2018) flicker hard mining."""
from __future__ import annotations

import numpy as np
import torch

from plumes import (
    evaluate_plume_controls,
    no_wind_reference_contrast,
)
from plants import (
    DetectionBox,
    evaluate_plant_detection,
    mine_temporal_flickers,
    retrain_with_hard_examples,
)
from plants.flicker_mining import PlantHead


def test_clustered_cmfsat_and_offline_controls():
    rng = np.random.default_rng(1)
    n_bg = 300
    z1 = rng.normal(0.0, 0.25, size=n_bg)
    x_dark = np.column_stack([z1, z1 + rng.normal(0, 0.015, n_bg), z1 + rng.normal(0, 0.015, n_bg), z1 + rng.normal(0, 0.015, n_bg)])
    z2 = rng.normal(0.6, 0.35, size=n_bg)
    x_bright = np.column_stack([z2, 0.7 * z2 + rng.normal(0, 0.015, n_bg), 0.5 * z2 + rng.normal(0, 0.015, n_bg), 0.4 * z2 + rng.normal(0, 0.015, n_bg)])
    X_bg = np.vstack([x_dark, x_bright])

    X_plant = X_bg.copy()
    plume_mask = np.zeros(len(X_plant), dtype=bool)
    plume_mask[:40] = True
    reversed_wind_mask = np.zeros(len(X_plant), dtype=bool)
    reversed_wind_mask[300:340] = True  # upwind control sector
    no2_sig = np.array([-1.0, -0.55, -0.18, -0.02])
    X_plant[plume_mask] += 0.06 * no2_sig[None, :]

    placebo_swir = np.array([0.0, 0.0, -1.0, -1.0])
    res = evaluate_plume_controls(
        X_plant,
        X_bg,
        plume_mask,
        reversed_wind_mask=reversed_wind_mask,
        X_nonplant_contrast=X_bg.copy(),
        signature_placebo_swir=placebo_swir,
        k=8,
        seed=1,
    )
    assert res["clustered_cmfsat_scr"] > res["smf_scr"]
    assert res["clustered_cmfsat_scr"] > 2.0
    assert abs(res["reversed_wind_control_scr"]) < 0.50
    assert abs(res["nonplant_control_mean_scr"]) < 0.35
    assert res["placebo_swir_scr"] < 0.25

    stack = np.ones((4, 7, 16, 16), dtype=np.float32) * -1.5
    stack[0, :2, 4:8, 4:8] -= 0.05
    c = no_wind_reference_contrast(stack, target_idx=0)
    assert c.shape == (7, 16, 16)
    assert np.all(np.isfinite(c))


def test_temporal_flicker_mining_and_confounder_breakdown():
    rng = np.random.default_rng(2)
    base_scene = rng.normal(0.5, 0.2, size=(1, 3, 40, 40)).astype(np.float32)
    seq = base_scene + rng.normal(0.0, 0.03, size=(6, 3, 40, 40)).astype(np.float32)

    dets = {}
    for d in range(6):
        boxes = []
        if d != 2:
            boxes.append(DetectionBox(date_idx=d, y0=10, x0=10, y1=18, x1=18, score=0.92, feature_vec=np.ones(6, np.float32)))
        else:
            boxes.append(DetectionBox(date_idx=d, y0=10, x0=10, y1=18, x1=18, score=0.35, feature_vec=np.ones(6, np.float32)))
        if d == 3:
            boxes.append(DetectionBox(date_idx=d, y0=25, x0=25, y1=32, x1=32, score=0.89, feature_vec=-np.ones(6, np.float32)))
        dets[d] = boxes

    mined = mine_temporal_flickers(dets, image_sequence=seq, conf_thresh=0.80, window=2, ncc_thresh=0.50, iou_thresh=0.20, min_support_dates=2)
    assert len(mined.hard_negatives) == 1
    assert len(mined.hard_positives) == 1
    assert len(mined.pseudo_positives) >= 4

    torch.manual_seed(2)
    model = PlantHead(6, hidden=16)
    X_base = np.vstack([np.ones((20, 6), np.float32), -np.ones((20, 6), np.float32)])
    y_base = np.concatenate([np.ones(20), np.zeros(20)])
    X_hn = np.array([mined.hard_negatives[0].feature_vec], dtype=np.float32)
    X_hp = np.array([mined.hard_positives[0].feature_vec], dtype=np.float32)
    retrained = retrain_with_hard_examples(model, X_base, y_base, X_hard_neg=X_hn, X_hard_pos=X_hp, epochs=60, lr=3e-3)
    with torch.no_grad():
        probs = torch.sigmoid(retrained(torch.from_numpy(X_base))).numpy()
    cats = ["plant"] * 20 + ["bright_roof", "cement", "steel", "refinery"] * 5
    metrics = evaluate_plant_detection(y_base, probs, categories=cats)
    assert metrics["ap"] > 0.90
    assert metrics["meets_ap_gate_025"] is True
    assert set(metrics["hard_negative_breakdown"].keys()) == {"bright_roof", "cement", "steel", "refinery"}


def test_wri_supervised_plant_training_blocked_without_approval():
    import pytest
    from scripts.kaggle_train_eval import run_plants_on_real_tiles

    model = PlantHead(4, hidden=8)
    X_dummy = np.ones((8, 4), dtype=np.float32)
    y_dummy = np.array([1, 1, 0, 0, 1, 0, 0, 0], dtype=np.float32)
    with pytest.raises(ValueError, match="blocked pending guide approval"):
        retrain_with_hard_examples(model, X_dummy, y_dummy, label_source="wri")

    res = run_plants_on_real_tiles([{"tile": "T1", "X": np.ones((4, 15, 320, 320), np.uint16), "P": np.ones((20, 20), np.float32) * 600.0}])
    assert res["status"] == "blocked_pending_guide_approval"
    assert res["f3_gate"] == "BLOCKED"
