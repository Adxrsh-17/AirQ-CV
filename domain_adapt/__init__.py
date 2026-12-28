"""Phase 5 / Paper 2 (Kshirsagar et al., 2026): Geographic bias audit & Unsupervised Deep CORAL."""

from domain_adapt.coral import (
    CORALConfig,
    CORALDomainAdapter,
    CORALSpectralNet,
    coral_loss,
    multi_layer_coral_loss,
    negative_transfer_guard,
    per_region_bias_audit,
)

__all__ = [
    "CORALConfig",
    "CORALDomainAdapter",
    "CORALSpectralNet",
    "coral_loss",
    "multi_layer_coral_loss",
    "negative_transfer_guard",
    "per_region_bias_audit",
]
