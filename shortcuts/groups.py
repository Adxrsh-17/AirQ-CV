"""Environment splitting (Steinmann et al. §6.1.4), band-group mapping, and conflict sample reweighting (§6.2.7)."""
from __future__ import annotations

from typing import Sequence
import numpy as np

from phase0.splits import assert_no_crutch_features

# Canonical band groups matching configs/spectral_contract.yaml and SpectralNet.
BAND_GROUPS: dict[str, tuple[str, ...]] = {
    "blue": ("B1", "B2", "T1", "T2"),
    "red_edge_vnir": ("B3", "B4", "B5", "B6", "B7", "B8", "B8A", "T3", "T4"),
    "swir": ("B11", "B12"),
    "vapor_cirrus": ("B9", "T9", "T10"),
    "season_aux": ("sin_doy", "cos_doy", "sun_elev", "sun_el", "doy_sin", "doy_cos"),
}


def resolve_band_group_indices(feature_names: Sequence[str]) -> dict[str, list[int]]:
    """Map canonical spectral & auxiliary band groups to column indices (case-insensitive prefix/exact)."""
    names_low = [str(f).lower() for f in feature_names]
    out: dict[str, list[int]] = {k: [] for k in BAND_GROUPS}
    out["all_spectral"] = []

    for idx, low in enumerate(names_low):
        is_season = False
        for grp, toks in BAND_GROUPS.items():
            tok_lows = tuple(t.lower() for t in toks)
            if any(low == t or low.startswith(t + "_") or low.endswith("_" + t) for t in tok_lows):
                out[grp].append(idx)
                if grp == "season_aux":
                    is_season = True
        if not is_season:
            out["all_spectral"].append(idx)
    return out


def compute_surface_albedo_proxy(X: np.ndarray, feature_names: Sequence[str]) -> np.ndarray:
    """Estimate coarse surface brightness/albedo strictly from VNIR/SWIR reflectance bands."""
    assert_no_crutch_features(feature_names)
    groups = resolve_band_group_indices(feature_names)
    albedo_cols = sorted(set(groups["red_edge_vnir"] + groups["swir"]))
    if not albedo_cols:
        albedo_cols = groups["all_spectral"]
    if not albedo_cols:
        albedo_cols = list(range(X.shape[1]))
    sub = np.asarray(X[:, albedo_cols], dtype=np.float64)
    return np.nanmean(sub, axis=1)


def _derive_climate_from_lat(lat: Sequence[float]) -> np.ndarray:
    """Coarse training-only macro-climate zone (never exposed as a model feature)."""
    abs_lat = np.abs(np.asarray(lat, dtype=np.float64))
    return np.where(
        abs_lat < 23.5,
        "tropical",
        np.where(abs_lat < 40.0, "subtropical", "temperate"),
    )


def assign_environment_groups(
    countries: Sequence[str],
    albedo_values: Sequence[float],
    climate_zones: Sequence[str] | None = None,
    lat: Sequence[float] | None = None,
    albedo_bins: int = 3,
    min_group_size: int = 1,
    conflict_mask: Sequence[bool] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """
    Partition samples into `(region x climate x albedo)` environments (Steinmann et al. §6.1.4),
    optionally refining by `conflict_mask` (shortcut-aligned vs. shortcut-conflicting slices
    from Zare & Nguyen [214] / Creager et al. [39] so Group DRO isolates worst-case regimes).

    Note: `country`, `climate_zones`, and `lat` are used strictly to construct training loss
    environments for Group DRO / diagnostics and are NEVER passed as model inputs.
    """
    c_arr = np.asarray(countries, dtype=str)
    alb = np.asarray(albedo_values, dtype=np.float64)
    if climate_zones is not None:
        clim_arr = np.asarray(climate_zones, dtype=str)
    elif lat is not None:
        clim_arr = _derive_climate_from_lat(lat)
    else:
        clim_arr = np.full(len(c_arr), "all_clim", dtype=str)

    finite_alb = alb[np.isfinite(alb)]
    if albedo_bins <= 1 or len(finite_alb) < albedo_bins:
        alb_labels = np.full(len(alb), "alb0", dtype=str)
    else:
        qs = np.linspace(0.0, 1.0, albedo_bins + 1)[1:-1]
        edges = np.quantile(finite_alb, qs)
        edges = np.unique(edges)
        b_idx = np.digitize(np.nan_to_num(alb, nan=float(np.median(finite_alb))), edges, right=False)
        alb_labels = np.asarray([f"alb{i}" for i in b_idx], dtype=str)

    if conflict_mask is not None:
        conf_arr = np.where(np.asarray(conflict_mask, dtype=bool), "conflict", "aligned")
        raw_names = np.asarray(
            [f"{r}|{cl}|{al}|{cf}" for r, cl, al, cf in zip(c_arr, clim_arr, alb_labels, conf_arr)],
            dtype=str,
        )
    else:
        raw_names = np.asarray([f"{r}|{cl}|{al}" for r, cl, al in zip(c_arr, clim_arr, alb_labels)], dtype=str)

    # Optionally merge tiny rare strata into coarse region-level bucket to avoid degenerate group variance.
    if min_group_size > 1:
        uniq, cnts = np.unique(raw_names, return_counts=True)
        rare = {u for u, cnt in zip(uniq, cnts) if cnt < min_group_size}
        if rare:
            raw_names = np.asarray(
                [
                    (f"{r}|{cl}|rare|{cf}" if conflict_mask is not None else f"{r}|{cl}|rare")
                    if nm in rare
                    else nm
                    for nm, r, cl, cf in zip(
                        raw_names,
                        c_arr,
                        clim_arr,
                        conf_arr if conflict_mask is not None else ["all"] * len(c_arr),
                    )
                ],
                dtype=str,
            )

    group_names, group_ids = np.unique(raw_names, return_inverse=True)
    return group_ids.astype(np.int64), [str(g) for g in group_names]


def compute_shortcut_sample_weights(
    group_ids: Sequence[int],
    shortcut_abs_residuals: Sequence[float] | None = None,
    group_power: float = 0.5,
    conflict_boost: float = 1.5,
    max_weight: float = 5.0,
) -> np.ndarray:
    """
    Compute balanced sample weights combining inverse group prevalence and low-capacity shortcut
    conflict magnitude (Steinmann et al. §5.1.2 Dagaev et al. + §6.2.7).

    Samples belonging to underrepresented environments OR exhibiting high residuals under a
    low-capacity shortcut probe (conflict samples where shortcuts fail) are up-weighted.
    """
    g = np.asarray(group_ids, dtype=np.int64)
    if len(g) == 0:
        return np.empty(0, dtype=np.float32)

    uniq, inv, cnts = np.unique(g, return_inverse=True, return_counts=True)
    w_grp = (float(np.mean(cnts)) / np.maximum(cnts.astype(np.float64), 1.0)) ** float(group_power)
    w = w_grp[inv]

    if shortcut_abs_residuals is not None and conflict_boost > 0.0:
        res = np.asarray(shortcut_abs_residuals, dtype=np.float64)
        finite = np.isfinite(res)
        if finite.any():
            scale = float(np.median(res[finite])) + 1e-6
            rel_err = np.clip(np.nan_to_num(res, nan=scale) / scale, 0.0, 4.0)
            # Soft emphasis on high-residual (shortcut-conflicting) samples
            w = w * (1.0 + float(conflict_boost) * np.tanh(rel_err / 2.0))

    w = np.clip(w, 1.0 / max_weight, float(max_weight))
    w = w / np.mean(w)
    return w.astype(np.float32)
