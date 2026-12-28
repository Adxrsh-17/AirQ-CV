"""Phase 0 baselines & controls: season-only, lat+DOY, location-only, wrong-day control, LightGBM bands."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

from phase0.splits import assert_no_crutch_features

HORIZONS_DAYS = (0, 5, 15, 30, 60, 120)
GASES = ("NO2", "CO", "SO2")


def _doy_from_yyyymmdd(days: Sequence[int | str]) -> np.ndarray:
    import datetime as dt
    out = np.empty(len(days), dtype=np.float64)
    for i, d in enumerate(days):
        s = str(d).strip().replace("-", "")[:8]
        out[i] = dt.date(int(s[:4]), int(s[4:6]), int(s[6:8])).timetuple().tm_yday
    return out


def season_basis(days: Sequence[int | str], k_harmonics: int = 2) -> np.ndarray:
    doy = _doy_from_yyyymmdd(days)
    cols = []
    for k in range(1, k_harmonics + 1):
        ang = 2.0 * np.pi * k * doy / 365.25
        cols.extend([np.sin(ang), np.cos(ang)])
    return np.column_stack(cols).astype(np.float32)


@dataclass
class SeasonOnlyBaseline:
    """Non-learned / harmonic day-of-year floor (no location, no S2, no per-pixel memory)."""
    k_harmonics: int = 2
    alpha: float = 1.0

    def fit(self, days: Sequence[int | str], y: np.ndarray) -> "SeasonOnlyBaseline":
        ok = np.isfinite(y)
        X = season_basis(days, self.k_harmonics)[ok]
        self._model = Ridge(alpha=self.alpha).fit(X, y[ok])
        return self

    def predict(self, days: Sequence[int | str]) -> np.ndarray:
        return self._model.predict(season_basis(days, self.k_harmonics)).astype(np.float32)


@dataclass
class LatDoyBaseline:
    """Diagnostic latitude + day-of-year baseline for unseen-country comparison (non-deliverable)."""
    k_harmonics: int = 2
    alpha: float = 1.0

    def _feat(self, lat: Sequence[float], days: Sequence[int | str]) -> np.ndarray:
        la = np.asarray(lat, dtype=np.float32)
        return np.column_stack([la, np.abs(la), season_basis(days, self.k_harmonics)]).astype(np.float32)

    def fit(self, lat: Sequence[float], days: Sequence[int | str], y: np.ndarray) -> "LatDoyBaseline":
        ok = np.isfinite(y)
        self._model = Ridge(alpha=self.alpha).fit(self._feat(lat, days)[ok], y[ok])
        return self

    def predict(self, lat: Sequence[float], days: Sequence[int | str]) -> np.ndarray:
        return self._model.predict(self._feat(lat, days)).astype(np.float32)


@dataclass
class LocationOnlyBaseline:
    """Within-region coordinate interpolation baseline (diagnostic benchmark only, never deliverable)."""
    n_neighbors: int = 8

    def fit(self, lat: Sequence[float], lon: Sequence[float], y: np.ndarray) -> "LocationOnlyBaseline":
        ok = np.isfinite(y)
        coords = np.column_stack([lat, lon]).astype(np.float64)[ok]
        k = max(1, min(self.n_neighbors, int(ok.sum())))
        self._model = KNeighborsRegressor(n_neighbors=k, weights="distance").fit(coords, y[ok])
        return self

    def predict(self, lat: Sequence[float], lon: Sequence[float]) -> np.ndarray:
        coords = np.column_stack([lat, lon]).astype(np.float64)
        return self._model.predict(coords).astype(np.float32)


class WrongDayControl:
    """Assign each row another observation from the same tile on a different date/year."""

    @staticmethod
    def select_indices(
        tile_ids: Sequence[str | int],
        days: Sequence[int | str],
        seed: int = 0,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        tids = np.asarray(tile_ids)
        doy = _doy_from_yyyymmdd(days)
        days_arr = np.asarray([str(d)[:8] for d in days])
        out = np.arange(len(tids), dtype=np.int64)
        by_tile: dict = {}
        for idx, t in enumerate(tids):
            by_tile.setdefault(t, []).append(idx)
        for idx, t in enumerate(tids):
            cands = [j for j in by_tile[t] if days_arr[j] != days_arr[idx]]
            if not cands:
                continue
            # Prefer nearest seasonal phase among distinct dates (tie-broken randomly)
            diffs = np.array([abs(((doy[j] - doy[idx] + 182.6) % 365.25) - 182.6) for j in cands])
            order = np.lexsort((rng.random(len(cands)), diffs))
            out[idx] = cands[int(order[0])]
        return out


@dataclass
class LightGBMBandsBaseline:
    """Tree baseline trained strictly on spectral band features (no memory crutches allowed)."""
    n_estimators: int = 200
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_child_samples: int = 50
    random_state: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: Sequence[str]) -> "LightGBMBandsBaseline":
        import lightgbm as lgb
        assert_no_crutch_features(feature_names)
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if not ok.any():
            raise ValueError("No finite training samples for LightGBMBandsBaseline")
        self.feature_names_ = list(feature_names)
        self._model = lgb.LGBMRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=min(self.min_child_samples, max(5, int(ok.sum() // 4))),
            subsample=0.7,
            subsample_freq=1,
            colsample_bytree=0.5,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1,
        ).fit(X[ok], y[ok])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X).astype(np.float32)
