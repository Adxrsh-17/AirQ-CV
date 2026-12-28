"""Unified verification protocol: R2, within-tile R2, MSE skill, and 95% tile-block bootstrap CIs."""
from __future__ import annotations

from typing import Mapping, Sequence
import numpy as np
import pandas as pd


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    ok = np.isfinite(y_t) & np.isfinite(y_p)
    if ok.sum() < 2:
        return float("nan")
    y_t, y_p = y_t[ok], y_p[ok]
    sst = float(np.sum((y_t - np.mean(y_t)) ** 2))
    if sst <= 1e-18:
        return float("nan")
    sse = float(np.sum((y_t - y_p) ** 2))
    return float(1.0 - sse / sst)


def mse_skill(y_true: np.ndarray, y_pred: np.ndarray, y_ref: np.ndarray) -> float:
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    y_r = np.asarray(y_ref, dtype=np.float64)
    ok = np.isfinite(y_t) & np.isfinite(y_p) & np.isfinite(y_r)
    if ok.sum() < 2:
        return float("nan")
    mse_m = float(np.mean((y_t[ok] - y_p[ok]) ** 2))
    mse_r = float(np.mean((y_t[ok] - y_r[ok]) ** 2))
    if mse_r <= 1e-18:
        return float("nan")
    return float(1.0 - mse_m / mse_r)


def within_tile_r2(y_true: np.ndarray, y_pred: np.ndarray, tile_ids: Sequence) -> float:
    """R2 after subtracting per-tile mean observation and prediction."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    t_arr = np.asarray(tile_ids)
    ok = np.isfinite(y_t) & np.isfinite(y_p)
    if ok.sum() < 3:
        return float("nan")
    y_t, y_p, t_arr = y_t[ok], y_p[ok], t_arr[ok]
    _, inv = np.unique(t_arr, return_inverse=True)
    cnt = np.bincount(inv)
    mu_t = np.bincount(inv, y_t) / np.maximum(cnt, 1)
    mu_p = np.bincount(inv, y_p) / np.maximum(cnt, 1)
    return r2_score(y_t - mu_t[inv], y_p - mu_p[inv])


def paired_tile_block_bootstrap(
    y_true: np.ndarray,
    y_model: np.ndarray,
    y_ref: np.ndarray,
    tile_ids: Sequence,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, float]:
    """Compute paired R2 difference and MSE skill vs reference with 95% CIs by resampling whole tiles."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_m = np.asarray(y_model, dtype=np.float64)
    y_r = np.asarray(y_ref, dtype=np.float64)
    t_arr = np.asarray(tile_ids)

    ok = np.isfinite(y_t) & np.isfinite(y_m) & np.isfinite(y_r)
    if ok.sum() < 4:
        return {
            "delta_r2": float("nan"), "delta_r2_lo": float("nan"), "delta_r2_hi": float("nan"),
            "skill_vs_ref": float("nan"), "skill_lo": float("nan"), "skill_hi": float("nan"),
            "n_tiles": 0, "n_obs": int(ok.sum()),
        }

    y_t, y_m, y_r, t_arr = y_t[ok], y_m[ok], y_r[ok], t_arr[ok]
    u_tiles, inv = np.unique(t_arr, return_inverse=True)
    n_tiles = len(u_tiles)

    e_m = np.bincount(inv, (y_t - y_m) ** 2, minlength=n_tiles)
    e_r = np.bincount(inv, (y_t - y_r) ** 2, minlength=n_tiles)
    sum_y = np.bincount(inv, y_t, minlength=n_tiles)
    sum_y2 = np.bincount(inv, y_t ** 2, minlength=n_tiles)
    cnt = np.bincount(inv, minlength=n_tiles)

    tot_n = float(cnt.sum())
    sst_pt = float(sum_y2.sum() - (sum_y.sum() ** 2) / max(tot_n, 1.0))
    delta_r2_pt = float((e_r.sum() - e_m.sum()) / max(sst_pt, 1e-18))
    skill_pt = float(1.0 - e_m.sum() / max(e_r.sum(), 1e-18))

    if n_tiles < 2:
        return {
            "delta_r2": delta_r2_pt, "delta_r2_lo": delta_r2_pt, "delta_r2_hi": delta_r2_pt,
            "skill_vs_ref": skill_pt, "skill_lo": skill_pt, "skill_hi": skill_pt,
            "n_tiles": n_tiles, "n_obs": len(y_t),
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_tiles, size=(n_boot, n_tiles))
    em_b = e_m[idx].sum(axis=1)
    er_b = e_r[idx].sum(axis=1)
    sy_b = sum_y[idx].sum(axis=1)
    sy2_b = sum_y2[idx].sum(axis=1)
    n_b = np.maximum(cnt[idx].sum(axis=1), 1.0)
    sst_b = np.maximum(sy2_b - (sy_b ** 2) / n_b, 1e-18)

    dr2_b = (er_b - em_b) / sst_b
    sk_b = 1.0 - em_b / np.maximum(er_b, 1e-18)

    return {
        "delta_r2": delta_r2_pt,
        "delta_r2_lo": float(np.percentile(dr2_b, 2.5)),
        "delta_r2_hi": float(np.percentile(dr2_b, 97.5)),
        "skill_vs_ref": skill_pt,
        "skill_lo": float(np.percentile(sk_b, 2.5)),
        "skill_hi": float(np.percentile(sk_b, 97.5)),
        "n_tiles": int(n_tiles),
        "n_obs": int(len(y_t)),
    }


def evaluate_multi_horizon(
    y_true_by_key: Mapping[tuple[str, int], np.ndarray],
    preds_by_model: Mapping[str, Mapping[tuple[str, int], np.ndarray]],
    tile_ids: Sequence,
    region: str = "all_unseen",
    ref_model: str = "season_only",
    n_boot: int = 500,
    seed: int = 0,
) -> pd.DataFrame:
    """Evaluate all (gas, lead_days) pairs against `ref_model` with 95% tile-block bootstrap CIs."""
    rows = []
    t_arr = np.asarray(tile_ids)
    for (gas, lead), y_t in sorted(y_true_by_key.items()):
        y_ref = preds_by_model[ref_model][(gas, lead)]
        for model_name, pred_map in preds_by_model.items():
            if (gas, lead) not in pred_map:
                continue
            y_p = pred_map[(gas, lead)]
            boot = paired_tile_block_bootstrap(y_t, y_p, y_ref, t_arr, n_boot=n_boot, seed=seed)
            rows.append({
                "region": region,
                "gas": gas,
                "lead_days": int(lead),
                "model": model_name,
                "R2": r2_score(y_t, y_p),
                "R2_inside": within_tile_r2(y_t, y_p, t_arr),
                "delta_R2_vs_season": boot["delta_r2"],
                "delta_R2_lo": boot["delta_r2_lo"],
                "delta_R2_hi": boot["delta_r2_hi"],
                "skill_vs_season": boot["skill_vs_ref"],
                "skill_lo": boot["skill_lo"],
                "skill_hi": boot["skill_hi"],
                "beats_season_95ci": bool(np.isfinite(boot["skill_lo"]) and boot["skill_lo"] > 0.0),
                "n_tiles": boot["n_tiles"],
                "n_obs": boot["n_obs"],
            })
    return pd.DataFrame(rows)
