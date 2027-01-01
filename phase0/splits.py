"""Locked spatial, country-holdout, and forward temporal splits with zero crutch validation."""
from __future__ import annotations

import datetime as dt
from typing import Iterable, Sequence
import numpy as np

DEFAULT_FORBIDDEN_TOKENS = (
    "lat",
    "lon",
    "latitude",
    "longitude",
    "country",
    "tile",
    "place",
    "clim",
    "climatology",
    "s5p",
    "no2_hist",
    "co_hist",
    "so2_hist",
    "weather",
    "era5",
    "blh",
    "wind",
    "plant_mw",
)


def assert_no_crutch_features(
    feature_names: Sequence[str],
    forbidden_tokens: Iterable[str] = DEFAULT_FORBIDDEN_TOKENS,
) -> None:
    """Reject coordinates, place IDs, climatology, weather, or S5P history in deliverable inputs."""
    toks = tuple(t.lower() for t in forbidden_tokens)
    bad = []
    for name in feature_names:
        low = str(name).lower()
        for tok in toks:
            if low == tok or low.startswith(tok + "_") or low.endswith("_" + tok):
                bad.append((name, tok))
                break
    if bad:
        raise ValueError(f"Forbidden crutch features detected in deliverable inputs: {bad}")


def make_country_folds(
    countries: Sequence[str],
    n_folds: int = 5,
    locked_countries: Sequence[str] = ("IND",),
    test_fold: int = 0,
) -> np.ndarray:
    """Assign whole countries to folds; locked_countries stay isolated in test_fold."""
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    if not (0 <= test_fold < n_folds):
        raise ValueError(f"test_fold {test_fold} out of range [0, {n_folds})")

    arr = np.asarray(countries, dtype=str)
    unique_c, counts = np.unique(arr, return_counts=True)
    locked_set = set(locked_countries)
    fold_of: dict[str, int] = {}
    fold_sizes = np.zeros(n_folds, dtype=np.float64)
    fold_sizes[test_fold] = 1e12  # prevent non-locked countries entering locked test fold

    for c in locked_set:
        if c in unique_c:
            fold_of[c] = test_fold

    non_locked = [(c, int(n)) for c, n in zip(unique_c, counts) if c not in locked_set]
    for c, n in sorted(non_locked, key=lambda x: (-x[1], x[0])):
        j = int(np.argmin(fold_sizes))
        fold_of[c] = j
        fold_sizes[j] += n

    return np.asarray([fold_of[c] for c in arr], dtype=np.int64)


def spatial_buffer_mask(
    lat: Sequence[float],
    lon: Sequence[float],
    is_test: Sequence[bool],
    buffer_km: float = 250.0,
) -> np.ndarray:
    """Return boolean mask of points within `buffer_km` of any test tile (to exclude from train)."""
    lat_a = np.asarray(lat, dtype=np.float64)
    lon_a = np.asarray(lon, dtype=np.float64)
    te = np.asarray(is_test, dtype=bool)
    if not te.any():
        return np.zeros(len(lat_a), dtype=bool)
    # Deduplicate (lat, lon) pairs so 5.5 km sub-cell tables do not allocate (N, N_te) float64 matrices
    all_pts = np.column_stack([lat_a, lon_a])
    uniq_pts, inv = np.unique(all_pts, axis=0, return_inverse=True)
    uniq_te = np.unique(all_pts[te], axis=0)
    u_lat = uniq_pts[:, 0]
    u_lon = uniq_pts[:, 1]
    t_lat = uniq_te[:, 0]
    t_lon = uniq_te[:, 1]
    cos_lat = np.cos(np.radians(u_lat))
    out_u = np.zeros(len(uniq_pts), dtype=bool)
    chunk = 1024
    for s in range(0, len(uniq_pts), chunk):
        e = min(s + chunk, len(uniq_pts))
        d_lat = (u_lat[s:e, None] - t_lat[None, :]) * 111.0
        d_lon = (u_lon[s:e, None] - t_lon[None, :]) * 111.0 * cos_lat[s:e, None]
        out_u[s:e] = (np.hypot(d_lat, d_lon) < float(buffer_km)).any(axis=1)
    return out_u[inv]


def _parse_calendar_date(val) -> dt.date:
    if isinstance(val, dt.datetime):
        return val.date()
    if isinstance(val, dt.date):
        return val
    s = str(val).strip().replace("-", "")
    if len(s) < 8 or not s[:8].isdigit():
        raise ValueError(f"Cannot parse calendar date from {val!r}")
    return dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))


def label_cutoff_rule_dict(cutoff_date: dt.date = dt.date(2024, 12, 31)) -> dict[str, str]:
    iso = cutoff_date.isoformat()
    return {
        "cutoff_date": iso,
        "lead_0": f"image_date <= {iso}",
        "other_leads": f"image_date + (lead + 2) days <= {iso}",
    }


def label_cutoff_mask(
    days: Sequence[int | str | dt.date],
    leads_days: Sequence[int] = (0, 5, 15, 30, 60, 120),
    cutoff_date: dt.date = dt.date(2024, 12, 31),
) -> np.ndarray:
    """
    Real-calendar-date per-(scene, lead) validity mask:
      - lead == 0: image_date <= cutoff_date
      - lead >  0: image_date + timedelta(days=lead + 2) <= cutoff_date
    Returns bool array of shape `(len(days), len(leads_days))`.
    """
    n_s = len(days)
    n_l = len(leads_days)
    out = np.zeros((n_s, n_l), dtype=bool)
    parsed = [_parse_calendar_date(d) for d in days]
    for h_idx, h_days in enumerate(leads_days):
        h_int = int(h_days)
        if h_int == 0:
            out[:, h_idx] = [d <= cutoff_date for d in parsed]
        else:
            delta = dt.timedelta(days=h_int + 2)
            out[:, h_idx] = [(d + delta) <= cutoff_date for d in parsed]
    return out


def _to_yyyymmdd(val) -> int:
    if isinstance(val, (int, np.integer)):
        return int(val)
    s = str(val).strip().replace("-", "")
    return int(s[:8])


def temporal_split_mask(
    days: Sequence[int | str],
    dev_end_yyyymmdd: int = 20241231,
    test_start_yyyymmdd: int = 20250101,
) -> dict[str, np.ndarray]:
    """Build strict forward-in-time masks with optional gap if test_start > dev_end + 1."""
    d_int = np.asarray([_to_yyyymmdd(d) for d in days], dtype=np.int64)
    return {
        "is_dev": d_int <= int(dev_end_yyyymmdd),
        "is_test_time": d_int >= int(test_start_yyyymmdd),
    }


FIXED_VAL_COUNTRIES: tuple[str, ...] = ("ITA", "MAR", "BRA", "JPN", "CAN")
FIXED_UNSEEN_TEST_COUNTRIES: tuple[str, ...] = ("AUS", "KOR", "ARG", "EGY", "TUR")
FIXED_LOCKED_TEST_COUNTRIES: tuple[str, ...] = ("IND",)


def select_nested_curve_tiers(
    days: Sequence[int | str],
    tiers: tuple[int, int, int] = (10, 30, 60),
) -> np.ndarray:
    """
    Partition up to 60 acquisition dates per tile into deterministic stratified nested tiers
    such that `tier <= 10` is a strict subset of `tier <= 30`, which is a strict subset of
    `tier <= 60`.
    """
    n = len(days)
    t10, t30, t60 = tiers
    out = np.full(n, t60, dtype=np.int16)
    if n == 0:
        return out
    order = np.argsort([_to_yyyymmdd(d) for d in days])
    k10 = set(np.unique(np.linspace(0, n - 1, min(n, t10)).astype(int)).tolist())
    rem_30 = [i for i in range(n) if i not in k10]
    need_30 = max(0, min(n, t30) - len(k10))
    if rem_30 and need_30 > 0:
        pick_30 = {rem_30[j] for j in np.unique(np.linspace(0, len(rem_30) - 1, min(len(rem_30), need_30)).astype(int))}
    else:
        pick_30 = set()
    for pos, orig_idx in enumerate(order):
        if pos in k10:
            out[orig_idx] = t10
        elif pos in pick_30:
            out[orig_idx] = t30
        else:
            out[orig_idx] = t60
    return out


def build_split_assignments(
    countries: Sequence[str],
    lat: Sequence[float],
    lon: Sequence[float],
    days: Sequence[int | str] | None = None,
    n_folds: int = 5,
    val_fold: int = 1,
    locked_countries: Sequence[str] = ("IND",),
    test_fold: int = 0,
    buffer_km: float = 250.0,
    dev_end_yyyymmdd: int = 20241231,
    test_start_yyyymmdd: int = 20250101,
    fixed_val_countries: Sequence[str] | None = None,
    fixed_unseen_test_countries: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """
    Assign each sample to train / val / locked_test / unseen_country_test / forward_test / excluded_buffer
    without spatial or temporal leaks.
    """
    if fixed_val_countries is None and (val_fold == test_fold or not (0 <= val_fold < n_folds)):
        raise ValueError(f"val_fold ({val_fold}) must be distinct from test_fold ({test_fold}) in [0, {n_folds})")

    c_arr = np.asarray(countries, dtype=str)
    folds = make_country_folds(c_arr, n_folds=n_folds, locked_countries=locked_countries, test_fold=test_fold)
    is_locked_geo = folds == test_fold
    if fixed_unseen_test_countries is not None:
        is_unseen_geo = np.isin(c_arr, list(fixed_unseen_test_countries)) & (~is_locked_geo)
    else:
        unseen_fold = 2 if n_folds > 2 and val_fold != 2 else (1 if val_fold != 1 else 0)
        is_unseen_geo = (folds == unseen_fold) & (~is_locked_geo) if unseen_fold != test_fold else np.zeros(len(folds), dtype=bool)
    if fixed_val_countries is not None:
        is_val_geo = np.isin(c_arr, list(fixed_val_countries)) & (~is_locked_geo) & (~is_unseen_geo)
    else:
        is_val_geo = (folds == val_fold) & (~is_locked_geo) & (~is_unseen_geo)

    near_locked = spatial_buffer_mask(lat, lon, is_locked_geo, buffer_km=buffer_km) & (~is_locked_geo)
    near_unseen = spatial_buffer_mask(lat, lon, is_unseen_geo, buffer_km=buffer_km) & (~is_unseen_geo)
    near_val = spatial_buffer_mask(lat, lon, is_val_geo, buffer_km=buffer_km) & (~is_val_geo)

    if days is not None:
        t_masks = temporal_split_mask(days, dev_end_yyyymmdd=dev_end_yyyymmdd, test_start_yyyymmdd=test_start_yyyymmdd)
        is_dev_time = t_masks["is_dev"]
        is_test_time = t_masks["is_test_time"]
    else:
        is_dev_time = np.ones(len(folds), dtype=bool)
        is_test_time = np.ones(len(folds), dtype=bool)

    train_mask = (~is_locked_geo) & (~near_locked) & (~is_unseen_geo) & (~near_unseen) & (~is_val_geo) & (~near_val) & is_dev_time
    val_mask = is_val_geo & is_dev_time
    locked_test_mask = is_locked_geo & is_test_time
    unseen_country_test_mask = is_unseen_geo & is_dev_time
    forward_test_mask = (~is_locked_geo) & (~near_locked) & (~is_unseen_geo) & (~is_val_geo) & is_test_time

    return {
        "folds": folds,
        "train": train_mask,
        "val": val_mask,
        "locked_test": locked_test_mask,
        "unseen_country_test": unseen_country_test_mask,
        "forward_test": forward_test_mask,
        "excluded_buffer": near_locked | near_unseen | near_val,
    }


def validate_strict_locked_splits(
    splits: dict[str, np.ndarray],
    countries: Sequence[str],
    lat: Sequence[float] | None = None,
    lon: Sequence[float] | None = None,
    require_india: bool = True,
    require_tamil_nadu: bool = True,
    min_locked_test: int = 1,
    min_unseen_country_test: int = 0,
    min_forward_test: int = 0,
    min_val: int = 1,
    min_train: int = 1,
) -> None:
    """
    Fail loudly if locked India/TN, unseen-country, forward-time, or validation split is missing.
    Never allow fallback to non-IND test folds or random/ad-hoc validation slicing.
    """
    c_arr = np.asarray(countries, dtype=str)
    if require_india and not np.any(c_arr == "IND"):
        raise RuntimeError("Missing locked India ('IND') test data; refusing fallback to non-IND test folds.")
    if require_tamil_nadu and lat is not None and lon is not None:
        lat_a = np.asarray(lat, dtype=np.float64)
        lon_a = np.asarray(lon, dtype=np.float64)
        has_tn = bool(np.any((c_arr == "IND") & (lat_a >= 8.0) & (lat_a <= 13.6) & (lon_a >= 76.2) & (lon_a <= 80.5)))
        if not has_tn:
            raise RuntimeError("Missing locked Tamil Nadu test tiles inside India; refusing non-TN test fallback.")
    if int(np.sum(splits["locked_test"])) < int(min_locked_test):
        raise RuntimeError(
            f"Locked IND test split has only {int(np.sum(splits['locked_test']))} samples (< {min_locked_test}); refusing fallback."
        )
    if int(np.sum(splits["unseen_country_test"])) < int(min_unseen_country_test):
        raise RuntimeError(
            f"Unseen-country test split has only {int(np.sum(splits['unseen_country_test']))} samples (< {min_unseen_country_test})."
        )
    if int(np.sum(splits["forward_test"])) < int(min_forward_test):
        raise RuntimeError(
            f"Forward time split has only {int(np.sum(splits['forward_test']))} samples (< {min_forward_test})."
        )
    if int(np.sum(splits["val"])) < int(min_val):
        raise RuntimeError(
            f"Validation split has only {int(np.sum(splits['val']))} samples (< {min_val}); refusing random/ad-hoc validation fallback."
        )
    if int(np.sum(splits["train"])) < int(min_train):
        raise RuntimeError(
            f"Training split has only {int(np.sum(splits['train']))} samples (< {min_train})."
        )
