"""Formal shortcut detection via perturbation scrambling, wrong-day probes, and simplicity-bias checks."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from phase0.baselines import WrongDayControl
from phase0.eval_protocol import mse_skill, r2_score, within_tile_r2
from phase0.splits import assert_no_crutch_features
from shortcuts.groups import compute_surface_albedo_proxy, resolve_band_group_indices


@dataclass
class SimplicityBiasProbe:
    """
    Steinmann et al. §5.1.2 simplicity-bias diagnostic (Dagaev et al. / SPARE rationale).

    Fits a low-capacity regularized linear model strictly on easy proxy cues
    (season harmonics + coarse mean albedo/brightness) and compares its test R^2 against
    a candidate full spectral model, also yielding per-sample shortcut residuals for §6.2.7.
    """
    alpha: float = 10.0
    max_shortcut_fraction: float = 0.85
    min_excess_r2: float = 0.03

    def _extract_easy_features(self, X: np.ndarray, feature_names: Sequence[str]) -> np.ndarray:
        assert_no_crutch_features(feature_names)
        groups = resolve_band_group_indices(feature_names)
        albedo = compute_surface_albedo_proxy(X, feature_names)[:, None]
        if groups["season_aux"]:
            easy = np.column_stack([X[:, groups["season_aux"]], albedo])
        else:
            easy = albedo
        return np.nan_to_num(easy, nan=0.0).astype(np.float64)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, feature_names: Sequence[str]) -> "SimplicityBiasProbe":
        easy = self._extract_easy_features(X_train, feature_names)
        ok = np.isfinite(y_train) & np.isfinite(easy).all(axis=1)
        if not ok.any():
            raise ValueError("No finite samples to fit SimplicityBiasProbe")
        self.feature_names_ = list(feature_names)
        self._mu = easy[ok].mean(axis=0)
        self._sd = np.maximum(easy[ok].std(axis=0), 1e-6)
        Z = (easy[ok] - self._mu) / self._sd
        self._model = Ridge(alpha=self.alpha).fit(Z, y_train[ok])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        easy = self._extract_easy_features(X, self.feature_names_)
        Z = (easy - self._mu) / self._sd
        return self._model.predict(Z).astype(np.float32)

    def residuals(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.abs(np.asarray(y, dtype=np.float64) - self.predict(X)).astype(np.float32)

    def audit(
        self,
        X_eval: np.ndarray,
        y_eval: np.ndarray,
        full_model_preds: np.ndarray,
    ) -> dict[str, float | bool]:
        y_low = self.predict(X_eval)
        r2_low = r2_score(y_eval, y_low)
        r2_full = r2_score(y_eval, full_model_preds)
        excess = r2_full - r2_low if (np.isfinite(r2_full) and np.isfinite(r2_low)) else float("nan")
        if np.isfinite(r2_full) and r2_full > 1e-6 and np.isfinite(r2_low):
            frac = float(np.clip(max(r2_low, 0.0) / r2_full, 0.0, 1.0))
        else:
            frac = 1.0 if (np.isfinite(r2_low) and r2_low >= r2_full) else 0.0

        flagged = bool(
            (np.isfinite(excess) and excess < self.min_excess_r2)
            or (np.isfinite(frac) and frac > self.max_shortcut_fraction)
            or (np.isfinite(r2_full) and r2_full <= 0.0)
        )
        return {
            "lowcap_shortcut_r2": float(r2_low),
            "full_model_r2": float(r2_full),
            "excess_over_shortcut_r2": float(excess),
            "shortcut_explained_fraction": float(frac),
            "shortcut_dominated": flagged,
        }


def run_perturbation_suite(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    feature_names: Sequence[str],
    tile_ids: Sequence | None = None,
    days: Sequence[int | str] | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Steinmann et al. §5.2 perturbation & scrambling checks for spectral vs. shortcut reliance.

    Returns DataFrame with R2, within-tile R2, MSE skill vs. clean pass, and ΔR2 drop per probe:
      - `intact`
      - `permute_s2_all`: permute all non-season spectral features across rows
      - `permute_blue_bands`: permute blue bands (B1, B2, T1) across rows
      - `permute_swir_land`: permute land/SWIR (B3..B8A, B11, B12) across rows (whac-a-mole check)
      - `permute_season_aux`: permute season_aux columns across rows
      - `wrong_day` / `wrong_day_blue_only` (when tile_ids & days are supplied)
    """
    assert_no_crutch_features(feature_names)
    rng = np.random.default_rng(seed)
    X_arr = np.asarray(X_eval, dtype=np.float32)
    y_arr = np.asarray(y_eval, dtype=np.float64)
    groups = resolve_band_group_indices(feature_names)

    y_clean = np.asarray(predict_fn(X_arr), dtype=np.float64)
    r2_clean = r2_score(y_arr, y_clean)

    probes: list[tuple[str, np.ndarray]] = [("intact", X_arr)]

    def _permute_cols(cols: list[int]) -> np.ndarray | None:
        if not cols:
            return None
        Xp = X_arr.copy()
        perm = rng.permutation(len(Xp))
        Xp[:, cols] = Xp[perm][:, cols]
        return Xp

    s2_cols = groups["all_spectral"]
    blue_cols = groups["blue"]
    land_cols = sorted(set(groups["red_edge_vnir"] + groups["swir"]))
    season_cols = groups["season_aux"]

    for name, cols in (
        ("permute_s2_all", s2_cols),
        ("permute_blue_bands", blue_cols),
        ("permute_swir_land", land_cols),
        ("permute_season_aux", season_cols),
    ):
        Xp = _permute_cols(cols)
        if Xp is not None:
            probes.append((name, Xp))

    if tile_ids is not None and days is not None:
        wr_idx = WrongDayControl.select_indices(tile_ids, days, seed=seed)
        if s2_cols:
            X_wd = X_arr.copy()
            X_wd[:, s2_cols] = X_arr[wr_idx][:, s2_cols]
            probes.append(("wrong_day", X_wd))
        if blue_cols:
            X_wb = X_arr.copy()
            X_wb[:, blue_cols] = X_arr[wr_idx][:, blue_cols]
            probes.append(("wrong_day_blue_only", X_wb))

    rows = []
    for probe_name, Xp in probes:
        yp = np.asarray(predict_fn(Xp), dtype=np.float64)
        r2_p = r2_score(y_arr, yp)
        r2_in = within_tile_r2(y_arr, yp, tile_ids) if tile_ids is not None else float("nan")
        delta = float(r2_p - r2_clean) if (np.isfinite(r2_p) and np.isfinite(r2_clean)) else float("nan")
        rows.append(
            {
                "probe": probe_name,
                "R2": r2_p,
                "R2_inside": r2_in,
                "delta_R2_vs_intact": delta,
                "retention_vs_clean_skill": mse_skill(y_arr, yp, y_clean) if probe_name != "intact" else 0.0,
                "mean_abs_pred_shift": float(np.nanmean(np.abs(yp - y_clean))),
            }
        )
    return pd.DataFrame(rows)


def brightness_jitter_sensitivity(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X_eval: np.ndarray,
    feature_names: Sequence[str],
    scale_factors: Sequence[float] = (0.85, 1.15),
) -> dict[str, float]:
    """
    Test Steinmann §6.4 'whac-a-mole' sensitivity to scalar surface-illumination/albedo shifts
    across optical bands (preserving ratios; excludes 1375 nm cirrus T10/B10).
    """
    assert_no_crutch_features(feature_names)
    groups = resolve_band_group_indices(feature_names)
    s2_cols = [
        c for c in groups["all_spectral"] if str(feature_names[c]).lower() not in ("t10", "b10")
    ]
    X_arr = np.asarray(X_eval, dtype=np.float32)
    y_clean = np.asarray(predict_fn(X_arr), dtype=np.float64)
    if not s2_cols:
        return {"max_mean_abs_shift": 0.0, "max_rms_shift": 0.0}

    mean_shifts, rms_shifts = [], []
    for alpha in scale_factors:
        Xj = X_arr.copy()
        Xj[:, s2_cols] = Xj[:, s2_cols] * float(alpha)
        yj = np.asarray(predict_fn(Xj), dtype=np.float64)
        diff = yj - y_clean
        mean_shifts.append(float(np.nanmean(np.abs(diff))))
        rms_shifts.append(float(np.sqrt(np.nanmean(diff ** 2))))
    return {
        "max_mean_abs_shift": max(mean_shifts),
        "max_rms_shift": max(rms_shifts),
    }
