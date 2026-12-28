"""Phase 3 / Paper 3 (Funk et al., 2001): Extreme-init k-means + Clustered CMFsat weak gas plume detector."""

from plumes.cmf import (
    NO2_BLUE_SIGNATURE,
    ClusteredCMFModel,
    apply_clustered_cmf,
    evaluate_plume_controls,
    extreme_centroid_init,
    fit_cluster_cmf,
    no_wind_reference_contrast,
    sampled_kmeans,
    simple_matched_filter,
)

__all__ = [
    "NO2_BLUE_SIGNATURE",
    "ClusteredCMFModel",
    "apply_clustered_cmf",
    "evaluate_plume_controls",
    "extreme_centroid_init",
    "fit_cluster_cmf",
    "no_wind_reference_contrast",
    "sampled_kmeans",
    "simple_matched_filter",
]
