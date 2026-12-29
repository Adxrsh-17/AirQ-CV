"""
Pre-registered Baselines (`season_only`, `location_only` where geographically valid,
`lightgbm_bands`) and `10 / 30 / 60`-date learning curve with tile-block uncertainty.

Pass/fail thresholds are pre-registered in `PRE_REGISTERED_LEARNING_CURVE_GATES` BEFORE any run.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np

from phase0.baselines import (
    GASES,
    HORIZONS_DAYS,
    LightGBMBandsBaseline,
    LocationOnlyBaseline,
    SeasonOnlyBaseline,
)
from phase0.eval_protocol import evaluate_multi_horizon, paired_tile_block_bootstrap, r2_score
from phase0.splits import FIXED_LOCKED_TEST_COUNTRIES, FIXED_UNSEEN_TEST_COUNTRIES, assert_no_crutch_features

# Explicitly stated BEFORE any run (anchored to AIRQ_PLAN_v2.md)
PRE_REGISTERED_LEARNING_CURVE_GATES: dict[str, Any] = {
    "uncertainty_unit": "tile_block_bootstrap",  # strictly resampled by whole `tile_ids`
    "n_boot": 500,
    "min_r2_lead0": {
        "NO2": 0.15,
        "CO": 0.30,
        "SO2": 0.00,  # honest threshold: must beat season_only 95% tile-CI to claim S2 signal
    },
    "require_beats_season_95ci": {"NO2": True, "CO": True, "SO2": True},
    "curve_sizes": (10, 30, 60),
    "curve_non_degradation_tol": -0.02,  # R2(60) >= R2(10) - 0.02 required on NO2/CO
}


def run_baseline_learning_curve(
    *,
    X: np.ndarray,
    Y: np.ndarray,
    days: np.ndarray,
    curve_tier: np.ndarray,
    tile_ids: Sequence[str],
    countries: Sequence[str],
    lat: np.ndarray,
    lon: np.ndarray,
    train_mask: np.ndarray,
    eval_mask: np.ndarray,
    feature_names: Sequence[str],
    eval_split_name: str = "val",
    horizons_days: Sequence[int] = HORIZONS_DAYS,
    gases: Sequence[str] = GASES,
    n_boot: int = 500,
    seed: int = 0,
    gates: dict[str, Any] = PRE_REGISTERED_LEARNING_CURVE_GATES,
) -> dict[str, Any]:
    """
    Run baselines (`season_only`, `location_only` only if geographically overlapping, `lightgbm_bands`)
    across nested `10 / 30 / 60`-date tiers, reporting pass/fail against pre-registered gates and
    strictly tile-block bootstrap uncertainty.
    """
    assert_no_crutch_features(feature_names)
    c_eval = {str(c).upper() for c in np.asarray(countries)[eval_mask].tolist()}
    c_train = {str(c).upper() for c in np.asarray(countries)[train_mask].tolist()}

    # Safety: refuse accidental final-test leakage if caller labels this as development
    if eval_split_name == "val":
        leaked = c_eval & (set(FIXED_LOCKED_TEST_COUNTRIES) | set(FIXED_UNSEEN_TEST_COUNTRIES))
        if leaked:
            raise RuntimeError(f"Development validation split contains held-out countries: {sorted(leaked)}")

    # LocationOnlyBaseline only applies when eval tiles share countries/regions with train
    location_applies = bool(len(c_eval & c_train) > 0)

    tier_arr = np.asarray(curve_tier, dtype=np.int64)
    curve_reports: list[dict[str, Any]] = []
    pass_fail_rows: list[dict[str, Any]] = []
    r2_by_gas_size: dict[str, dict[int, float]] = {g: {} for g in gases}

    for k_dates in gates.get("curve_sizes", (10, 30, 60)):
        in_tier = tier_arr <= int(k_dates)
        tr_k = train_mask & in_tier
        ev_k = eval_mask & in_tier
        if not tr_k.any() or not ev_k.any():
            curve_reports.append({"curve_dates": int(k_dates), "status": "insufficient_rows"})
            continue

        y_true_map: dict[tuple[str, int], np.ndarray] = {}
        preds_by_model: dict[str, dict[tuple[str, int], np.ndarray]] = {
            "season_only": {},
            "lightgbm_bands": {},
        }
        if location_applies:
            preds_by_model["location_only"] = {}

        for g_idx, g_name in enumerate(gases):
            for h_idx, h_days in enumerate(horizons_days):
                if h_idx >= Y.shape[1]:
                    continue
                y_all = Y[:, h_idx, g_idx]
                ok_tr = tr_k & np.isfinite(y_all) & np.isfinite(X).all(axis=1)
                ok_ev = ev_k & np.isfinite(y_all) & np.isfinite(X).all(axis=1)
                if ok_tr.sum() < 12 or ok_ev.sum() < 6:
                    continue

                y_true_map[(g_name, int(h_days))] = y_all[ev_k]
                sb = SeasonOnlyBaseline().fit(days[ok_tr], y_all[ok_tr])
                preds_by_model["season_only"][(g_name, int(h_days))] = sb.predict(days[ev_k])

                if location_applies:
                    loc_b = LocationOnlyBaseline().fit(lat[ok_tr], lon[ok_tr], y_all[ok_tr])
                    preds_by_model["location_only"][(g_name, int(h_days))] = loc_b.predict(lat[ev_k], lon[ev_k])

                lgb_m = LightGBMBandsBaseline(
                    n_estimators=120,
                    min_child_samples=min(20, max(5, int(ok_tr.sum() // 5))),
                    random_state=seed,
                ).fit(X[ok_tr], y_all[ok_tr], feature_names)
                preds_by_model["lightgbm_bands"][(g_name, int(h_days))] = lgb_m.predict(X[ev_k])

        if not y_true_map:
            curve_reports.append({"curve_dates": int(k_dates), "status": "no_valid_horizons"})
            continue

        df = evaluate_multi_horizon(
            y_true_map,
            preds_by_model,
            tile_ids=np.asarray(tile_ids)[ev_k],
            region=eval_split_name,
            ref_model="season_only",
            n_boot=n_boot,
            seed=seed,
        )
        rows = df.to_dict(orient="records")
        curve_reports.append(
            {
                "curve_dates": int(k_dates),
                "n_train": int(tr_k.sum()),
                "n_eval": int(ev_k.sum()),
                "n_eval_tiles": int(len(set(np.asarray(tile_ids)[ev_k].tolist()))),
                "location_baseline_applies": location_applies,
                "metrics": rows,
            }
        )

        # Evaluate lead-0 pass/fail gates at each tier
        for row in rows:
            if row["model"] == "lightgbm_bands" and int(row["lead_days"]) == 0:
                g = row["gas"]
                r2_val = float(row["R2"])
                r2_by_gas_size[g][int(k_dates)] = r2_val
                min_req = float(gates["min_r2_lead0"].get(g, 0.0))
                need_ci = bool(gates["require_beats_season_95ci"].get(g, True))
                passed = bool(np.isfinite(r2_val) and (r2_val >= min_req) and ((not need_ci) or row["beats_season_95ci"]))
                pass_fail_rows.append(
                    {
                        "curve_dates": int(k_dates),
                        "gas": g,
                        "lead_days": 0,
                        "R2": round(r2_val, 4),
                        "gate_min_r2": min_req,
                        "delta_R2_vs_season": round(float(row["delta_R2_vs_season"]), 4),
                        "delta_R2_95ci_tile": [round(float(row["delta_R2_lo"]), 4), round(float(row["delta_R2_hi"]), 4)],
                        "beats_season_95ci": bool(row["beats_season_95ci"]),
                        "n_tiles": int(row["n_tiles"]),
                        "verdict": "PASS" if passed else "FAIL",
                    }
                )

    curve_slope_checks: list[dict[str, Any]] = []
    tol = float(gates.get("curve_non_degradation_tol", -0.02))
    for g in gases:
        if 10 in r2_by_gas_size[g] and 60 in r2_by_gas_size[g]:
            d_60_10 = float(r2_by_gas_size[g][60] - r2_by_gas_size[g][10])
            curve_slope_checks.append(
                {
                    "gas": g,
                    "r2_10d": round(r2_by_gas_size[g][10], 4),
                    "r2_30d": round(r2_by_gas_size[g].get(30, float("nan")), 4),
                    "r2_60d": round(r2_by_gas_size[g][60], 4),
                    "delta_60_minus_10": round(d_60_10, 4),
                    "verdict": "PASS" if d_60_10 >= tol else "FAIL",
                }
            )

    return {
        "pre_registered_gates": gates,
        "eval_split": eval_split_name,
        "location_baseline_applies": location_applies,
        "location_baseline_note": (
            "Included (train/eval share countries)"
            if location_applies
            else "Skipped (cross-country held-out split; coordinate KNN extrapolates foreign averages)"
        ),
        "curve_reports": curve_reports,
        "lead0_gate_verdicts": pass_fail_rows,
        "learning_curve_60_vs_10": curve_slope_checks,
    }
