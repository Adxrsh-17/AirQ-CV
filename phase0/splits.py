"""Locked spatial, country-holdout, and forward temporal splits with zero crutch validation."""
from __future__ import annotations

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
    d_lat = (lat_a[:, None] - lat_a[te][None, :]) * 111.0
    d_lon = (lon_a[:, None] - lon_a[te][None, :]) * 111.0 * np.cos(np.radians(lat_a))[:, None]
    dist_km = np.hypot(d_lat, d_lon)
    return (dist_km < float(buffer_km)).any(axis=1)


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
) -> dict[str, np.ndarray]:
    """Assign each sample to train / val / locked_test / excluded_buffer without spatial or temporal leaks."""
    if val_fold == test_fold or not (0 <= val_fold < n_folds):
        raise ValueError(f"val_fold ({val_fold}) must be distinct from test_fold ({test_fold}) in [0, {n_folds})")

    folds = make_country_folds(countries, n_folds=n_folds, locked_countries=locked_countries, test_fold=test_fold)
    is_locked_geo = folds == test_fold
    near_locked = spatial_buffer_mask(lat, lon, is_locked_geo, buffer_km=buffer_km) & (~is_locked_geo)
    is_val_geo = (folds == val_fold) & (~is_locked_geo)
    near_val = spatial_buffer_mask(lat, lon, is_val_geo, buffer_km=buffer_km) & (~is_val_geo)

    if days is not None:
        t_masks = temporal_split_mask(days, dev_end_yyyymmdd=dev_end_yyyymmdd, test_start_yyyymmdd=test_start_yyyymmdd)
        is_dev_time = t_masks["is_dev"]
        is_test_time = t_masks["is_test_time"]
    else:
        is_dev_time = np.ones(len(folds), dtype=bool)
        is_test_time = np.ones(len(folds), dtype=bool)

    train_mask = (~is_locked_geo) & (~near_locked) & (~is_val_geo) & (~near_val) & is_dev_time
    val_mask = is_val_geo & is_dev_time
    # Locked test evaluates on locked countries across dev/test OR strictly forward test windows
    locked_test_mask = is_locked_geo & is_test_time
    forward_test_mask = (~is_locked_geo) & (~near_locked) & is_test_time

    return {
        "folds": folds,
        "train": train_mask,
        "val": val_mask,
        "locked_test": locked_test_mask,
        "forward_test": forward_test_mask,
        "excluded_buffer": near_locked | near_val,
    }


def validate_strict_locked_splits(
    splits: dict[str, np.ndarray],
    countries: Sequence[str],
    lat: Sequence[float] | None = None,
    lon: Sequence[float] | None = None,
    require_india: bool = True,
    require_tamil_nadu: bool = True,
    min_locked_test: int = 1,
    min_val: int = 1,
    min_train: int = 1,
) -> None:
    """
    Fail loudly if locked India/TN test data or validation split is missing.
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
    if int(np.sum(splits["val"])) < int(min_val):
        raise RuntimeError(
            f"Validation split has only {int(np.sum(splits['val']))} samples (< {min_val}); refusing random/ad-hoc validation fallback."
        )
    if int(np.sum(splits["train"])) < int(min_train):
        raise RuntimeError(
            f"Training split has only {int(np.sum(splits['train']))} samples (< {min_train})."
        )
