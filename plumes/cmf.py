"""
Funk et al. (2001): Clustering to Improve Matched Filter Detection of Weak Gas Plumes.

Implements:
  1. Extreme centroid initialization along +/- Z*sigma of the top PCs (Section IV.A, Table II).
  2. Sampled k-means partitioning to reduce within-class background clutter (Section I.D, IV.B).
  3. Per-cluster Clutter Matched Filter (CMF, Eq. 5-10) and Saturated CMF (CMFsat) with SVD
     eigenvalue floor so tiny cluster eigenvalues do not amplify noise.
  4. Wind-free same-tile reference contrast and offline control checks (non-plant & placebo bands).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


# Relative NO2 optical absorption across L1C bands B01(443), B02(492), B03(560), B04(665 nm)
NO2_BLUE_SIGNATURE = np.array([-1.0, -0.55, -0.18, -0.02], dtype=np.float64)


@dataclass
class ClusteredCMFModel:
    centroids: np.ndarray
    means: list[np.ndarray]
    filters: list[np.ndarray]
    n_clusters: int
    saturated: bool
    sat_floor_frac: float


def extreme_centroid_init(
    X: np.ndarray,
    k: int,
    z_sigma: float = 3.0,
) -> np.ndarray:
    """Initialize k centroids at +/- z_sigma extrema along the top principal components (Funk et al. Table II)."""
    Xf = np.asarray(X, dtype=np.float64)
    n, d = Xf.shape
    if k < 1:
        raise ValueError("k must be >= 1")
    mu = Xf.mean(axis=0, keepdims=True)
    Xc = Xf - mu
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    proj = Xc @ vt.T
    stds = np.maximum(proj.std(axis=0), 1e-8)

    n_pcs = min(8, d, max(1, int(np.ceil(np.log2(max(k, 2))))))
    centers = np.repeat(mu, k, axis=0)
    for c_idx in range(k):
        # Binary Gray-style sign pattern across the top n_pcs principal directions
        offset = np.zeros(d, dtype=np.float64)
        for p_idx in range(n_pcs):
            sign = 1.0 if ((c_idx >> p_idx) & 1) else -1.0
            offset += sign * float(z_sigma) * stds[p_idx] * vt[p_idx]
        centers[c_idx] = mu[0] + offset
    return centers


def sampled_kmeans(
    X: np.ndarray,
    k: int = 12,
    sample_frac: float = 0.10,
    max_iter: int = 15,
    z_sigma: float = 3.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sampled k-means with extreme centroid initialization (Funk et al. §I.D & §IV.A).
    Uses a fresh subsample on each iteration and assigns all pixels at convergence.
    """
    Xf = np.asarray(X, dtype=np.float64)
    n = len(Xf)
    if k > 32:
        # Guard against Funk et al. §V caveat (e.g. k=80 corrupting covariance estimates)
        k = min(k, 32)
    rng = np.random.default_rng(seed)
    centers = extreme_centroid_init(Xf, k=k, z_sigma=z_sigma)
    sample_n = max(min(n, k * 8), int(np.ceil(sample_frac * n)))

    for _ in range(max_iter):
        idx = rng.choice(n, size=min(sample_n, n), replace=False)
        sub = Xf[idx]
        dists = np.sum((sub[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels_sub = np.argmin(dists, axis=1)
        new_centers = centers.copy()
        moved = False
        for j in range(k):
            mk = labels_sub == j
            if mk.any():
                c_new = sub[mk].mean(axis=0)
                if np.any(np.abs(c_new - centers[j]) > 1e-6):
                    moved = True
                new_centers[j] = c_new
        centers = new_centers
        if not moved:
            break

    full_dists = np.sum((Xf[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    labels = np.argmin(full_dists, axis=1).astype(np.int64)
    return labels, centers


def _cmf_vector(
    X_cluster: np.ndarray,
    signature_b: np.ndarray,
    saturated: bool = True,
    sat_floor_frac: float = 1e-3,
    reg_eps: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (mean u_j, unit-variance filter q_j) for one surface cluster (Eqs. 5, 8-10)."""
    u_j = X_cluster.mean(axis=0)
    Xc = X_cluster - u_j
    n_j, d = Xc.shape
    b = np.asarray(signature_b, dtype=np.float64)

    if n_j <= d + 2:
        # Insufficient cluster samples for reliable inverse covariance -> stabilized diagonal SMF fallback
        var = np.maximum(np.var(Xc, axis=0), reg_eps)
        inv_b = b / var
        denom = float(np.sqrt(max(float(b @ inv_b), 1e-12)))
        return u_j, inv_b / denom

    cov = (Xc.T @ Xc) / float(n_j)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, reg_eps)
    if saturated:
        floor = max(reg_eps, float(sat_floor_frac) * float(np.max(eigvals)))
        eigvals = np.maximum(eigvals, floor)
    inv_cov = (eigvecs / eigvals[None, :]) @ eigvecs.T
    num = inv_cov @ b
    denom = float(np.sqrt(max(float(b @ num), 1e-12)))
    return u_j, num / denom


def simple_matched_filter(
    X: np.ndarray,
    signature_b: np.ndarray,
    X_bg: np.ndarray | None = None,
) -> np.ndarray:
    """Global Simple Matched Filter (SMF, Eq. 4 baseline)."""
    bg = np.asarray(X_bg if X_bg is not None else X, dtype=np.float64)
    Xf = np.asarray(X, dtype=np.float64)
    mu = bg.mean(axis=0)
    b = np.asarray(signature_b, dtype=np.float64)
    b_unit = b / max(float(np.linalg.norm(b)), 1e-12)
    proj = (Xf - mu) @ b_unit
    bg_std = max(float(np.std((bg - mu) @ b_unit)), 1e-8)
    return (proj / bg_std).astype(np.float32)


def fit_cluster_cmf(
    X_bg: np.ndarray,
    signature_b: np.ndarray,
    k: int = 12,
    saturated: bool = True,
    sat_floor_frac: float = 1e-3,
    min_cluster_pixels: int = 20,
    seed: int = 0,
) -> ClusteredCMFModel:
    """Fit Funk et al. clustered CMF / CMFsat model purely from background/reference surface pixels."""
    bg = np.asarray(X_bg, dtype=np.float64)
    b = np.asarray(signature_b, dtype=np.float64)
    k_eff = min(k, max(1, len(bg) // max(min_cluster_pixels, 1)))
    if k_eff <= 1:
        u_g, q_g = _cmf_vector(bg, b, saturated=saturated, sat_floor_frac=sat_floor_frac)
        return ClusteredCMFModel(
            centroids=u_g[None, :],
            means=[u_g],
            filters=[q_g],
            n_clusters=1,
            saturated=saturated,
            sat_floor_frac=sat_floor_frac,
        )

    labels, centers = sampled_kmeans(bg, k=k_eff, seed=seed)
    u_global, q_global = _cmf_vector(bg, b, saturated=saturated, sat_floor_frac=sat_floor_frac)
    means, filters = [], []
    for j in range(k_eff):
        mk = labels == j
        if int(mk.sum()) >= max(min_cluster_pixels, bg.shape[1] + 2):
            u_j, q_j = _cmf_vector(bg[mk], b, saturated=saturated, sat_floor_frac=sat_floor_frac)
        else:
            u_j, q_j = u_global, q_global
        means.append(u_j)
        filters.append(q_j)
    return ClusteredCMFModel(
        centroids=centers,
        means=means,
        filters=filters,
        n_clusters=k_eff,
        saturated=saturated,
        sat_floor_frac=sat_floor_frac,
    )


def apply_clustered_cmf(X_target: np.ndarray, model: ClusteredCMFModel) -> np.ndarray:
    """Score target pixels in sigma (SCR) units using per-cluster CMF / CMFsat vectors (Eq. 10)."""
    Xt = np.asarray(X_target, dtype=np.float64)
    dists = np.sum((Xt[:, None, :] - model.centroids[None, :, :]) ** 2, axis=2)
    labels = np.argmin(dists, axis=1)
    out = np.zeros(len(Xt), dtype=np.float32)
    for j in range(model.n_clusters):
        mk = labels == j
        if mk.any():
            out[mk] = ((Xt[mk] - model.means[j]) @ model.filters[j]).astype(np.float32)
    return out


def no_wind_reference_contrast(
    log_stack: np.ndarray,
    target_idx: int,
    surface_band_indices: tuple[int, ...] = (4, 5, 6),
    n_ref: int = 4,
) -> np.ndarray:
    """
    Build a same-tile surface-matched log-reflectance contrast image WITHOUT wind or S5P.
    Selects the `n_ref` other clear dates minimizing median surface change in NIR/SWIR bands
    (where NO2 has zero absorption), returning target - mean(refs).
    """
    L = np.asarray(log_stack, dtype=np.float64)  # (T, B, H, W)
    n_dates = L.shape[0]
    if n_dates < 2:
        raise ValueError("Need at least 2 dates for wind-free same-tile reference contrast")
    tgt = L[target_idx]
    surf_tgt = tgt[list(surface_band_indices)]
    cands = []
    for i in range(n_dates):
        if i == target_idx:
            continue
        diff = surf_tgt - L[i, list(surface_band_indices)]
        ok = np.isfinite(diff).all(axis=0)
        if float(ok.mean()) < 0.25:
            continue
        score = float(np.nanstd(diff[:, ok]))
        cands.append((score, i))
    if not cands:
        other = [i for i in range(n_dates) if i != target_idx]
        chosen = other[: min(n_ref, len(other))]
    else:
        cands.sort(key=lambda x: x[0])
        chosen = [i for _, i in cands[: min(n_ref, len(cands))]]
    ref = np.nanmean(L[chosen], axis=0)
    contrast = tgt - ref
    # Remove scene-wide scalar offset per band (s2_no2_plume2.py convention)
    med = np.nanmedian(contrast, axis=(1, 2), keepdims=True)
    return (contrast - np.nan_to_num(med, nan=0.0)).astype(np.float32)


def evaluate_plume_controls(
    X_plant_contrast: np.ndarray,
    X_bg_ref: np.ndarray,
    plume_mask: np.ndarray,
    reversed_wind_mask: np.ndarray | None = None,
    X_nonplant_contrast: np.ndarray | None = None,
    signature_blue: np.ndarray = NO2_BLUE_SIGNATURE,
    signature_placebo_swir: np.ndarray | None = None,
    k: int = 12,
    seed: int = 0,
) -> dict[str, float]:
    """
    Compare Clustered CMFsat vs Unclustered CMF and SMF using offline plume controls:
      - SCR on plant downwind pixels (wind used ONLY here for evaluation)
      - Reversed-wind / upwind control sector (eval-only, SCR must drop near 0)
      - Non-plant site false-alarm control (SCR must drop near 0)
      - Placebo red/SWIR signature control (SCR must drop near 0)
    """
    pm = np.asarray(plume_mask, dtype=bool).ravel()
    Xp = np.asarray(X_plant_contrast, dtype=np.float64)
    Xb = np.asarray(X_bg_ref, dtype=np.float64)

    smf_scores = simple_matched_filter(Xp, signature_blue, X_bg=Xb)
    unc_model = fit_cluster_cmf(Xb, signature_blue, k=1, saturated=True, seed=seed)
    unc_scores = apply_clustered_cmf(Xp, unc_model)
    clu_model = fit_cluster_cmf(Xb, signature_blue, k=k, saturated=True, seed=seed)
    clu_scores = apply_clustered_cmf(Xp, clu_model)

    def _scr(scores: np.ndarray, mask: np.ndarray) -> float:
        bg_vals = scores[~mask]
        fg_vals = scores[mask]
        if not mask.any() or not (~mask).any():
            return float("nan")
        denom = max(float(np.std(bg_vals)), 1e-8)
        return float((np.mean(fg_vals) - np.mean(bg_vals)) / denom)

    res: dict[str, float] = {
        "smf_scr": _scr(smf_scores, pm),
        "unclustered_cmf_scr": _scr(unc_scores, pm),
        "clustered_cmfsat_scr": _scr(clu_scores, pm),
    }

    if reversed_wind_mask is not None:
        rwm = np.asarray(reversed_wind_mask, dtype=bool).ravel()
        res["reversed_wind_control_scr"] = _scr(clu_scores, rwm)

    if X_nonplant_contrast is not None:
        np_scores = apply_clustered_cmf(X_nonplant_contrast, clu_model)
        res["nonplant_control_mean_scr"] = float(np.mean(np_scores[pm])) if pm.any() else float(np.mean(np_scores))

    if signature_placebo_swir is not None:
        plc_model = fit_cluster_cmf(Xb, signature_placebo_swir, k=k, saturated=True, seed=seed)
        plc_scores = apply_clustered_cmf(Xp, plc_model)
        res["placebo_swir_scr"] = _scr(plc_scores, pm)

    return res
