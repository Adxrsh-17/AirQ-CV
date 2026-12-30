"""WorldNet Model-1 architecture & 18-band causal dataset builder adapted from AirQ @ final-models."""
from worldnet.architecture import (
    GASES,
    HORIZONS_DAYS,
    LARGE_WIDTHS,
    SMALL_WIDTHS,
    Block,
    Encoder,
    WorldNet,
    day_length,
    from_scale,
    noon_height,
    sun_inputs,
    to_scale,
    worldnet_loss,
)

__all__ = [
    "Block",
    "Encoder",
    "GASES",
    "HORIZONS_DAYS",
    "LARGE_WIDTHS",
    "SMALL_WIDTHS",
    "WorldNet",
    "day_length",
    "from_scale",
    "noon_height",
    "sun_inputs",
    "to_scale",
    "worldnet_loss",
]
