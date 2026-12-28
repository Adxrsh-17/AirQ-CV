"""Phase 4 / Paper 4 (Jin et al., 2018): Unsupervised temporal-flicker hard mining for plant detection."""

from plants.flicker_mining import (
    DetectionBox,
    MinedExamples,
    compute_iou,
    evaluate_plant_detection,
    mine_temporal_flickers,
    normalized_cross_correlation,
    retrain_with_hard_examples,
)

__all__ = [
    "DetectionBox",
    "MinedExamples",
    "compute_iou",
    "evaluate_plant_detection",
    "mine_temporal_flickers",
    "normalized_cross_correlation",
    "retrain_with_hard_examples",
]
