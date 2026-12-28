"""Phase 2 (Steinmann et al., 2024): Shortcut detection, environment splitting, and Group DRO mitigation."""

from shortcuts.groups import (
    BAND_GROUPS,
    assign_environment_groups,
    compute_shortcut_sample_weights,
    compute_surface_albedo_proxy,
    resolve_band_group_indices,
)
from shortcuts.detection import (
    SimplicityBiasProbe,
    brightness_jitter_sensitivity,
    run_perturbation_suite,
)
from shortcuts.group_dro import GroupDROConfig, GroupDROTrainer, SpectralBandNet

__all__ = [
    "BAND_GROUPS",
    "GroupDROConfig",
    "GroupDROTrainer",
    "SimplicityBiasProbe",
    "SpectralBandNet",
    "assign_environment_groups",
    "brightness_jitter_sensitivity",
    "compute_shortcut_sample_weights",
    "compute_surface_albedo_proxy",
    "resolve_band_group_indices",
    "run_perturbation_suite",
]
