"""Read-only GeoTIFF structure and stored-grid diagnostics for Phase 0.

Pixel spacing describes the exported raster grid, never the native sensor
footprint or effective resolution. No pixels are modified or resampled here.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import rasterio
from pyproj import CRS, Geod, Transformer
from pyproj.exceptions import CRSError
from rasterio.errors import RasterioError
from rasterio.warp import transform_bounds


class _RasterWarnings(logging.Handler):
    """Collect GDAL warnings associated with this thread's read-only inspection."""

    def __init__(self, destination: list[str]) -> None:
        super().__init__(level=logging.WARNING)
        self.destination = destination
        self.thread_id = threading.get_ident()

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread == self.thread_id:
            message = record.getMessage()
            if message not in self.destination:
                self.destination.append(message)


def json_number(value: float | None) -> float | str | None:
    """Preserve nonfinite metadata explicitly while emitting strict JSON."""
    if value is None:
        return None
    value = float(value)
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    return value


def _strict_json_value(value: Any) -> Any:
    if isinstance(value, float):
        return json_number(value)
    if isinstance(value, dict):
        return {key: _strict_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict_json_value(item) for item in value]
    return value


def validate_geometry(record: dict[str, Any]) -> list[str]:
    """Validate declared geometry without imposing a particular study grid."""
    errors = []
    for key in ("width", "height", "count"):
        if not isinstance(record.get(key), int) or record[key] <= 0:
            errors.append(f"invalid_{key}")
    try:
        CRS.from_user_input(record.get("crs"))
    except (ValueError, TypeError, CRSError):
        errors.append("missing_or_invalid_crs")
    transform = record.get("transform", [])
    if len(transform) != 6 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in transform):
        errors.append("invalid_transform")
    else:
        a, b, _, d, e, _ = transform
        if a * e - b * d == 0:
            errors.append("degenerate_transform")
    bounds = record.get("bounds", [])
    if len(bounds) != 4 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in bounds):
        errors.append("invalid_bounds")
    elif bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
        errors.append("degenerate_or_reversed_bounds")
    geographic_bounds = record.get("geographic_bounds")
    if geographic_bounds is not None:
        if len(geographic_bounds) != 4 or not all(math.isfinite(x) for x in geographic_bounds):
            errors.append("invalid_geographic_bounds")
        elif not (
            -180 <= geographic_bounds[0] < geographic_bounds[2] <= 180
            and -90 <= geographic_bounds[1] < geographic_bounds[3] <= 90
        ):
            errors.append("invalid_or_dateline_crossing_geographic_bounds")
    return errors


def _pixel_spacing(dataset: Any, crs: CRS) -> dict[str, Any]:
    """Estimate geodesic distances for one stored pixel at three grid rows."""
    converter = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    geod = Geod(ellps="WGS84")
    estimates = []
    for label, row in (("top", 0.5), ("center", dataset.height / 2), ("bottom", dataset.height - 0.5)):
        col = dataset.width / 2
        x0 = dataset.transform.a * col + dataset.transform.b * row + dataset.transform.c
        y0 = dataset.transform.d * col + dataset.transform.e * row + dataset.transform.f
        x1, y1 = x0 + dataset.transform.a, y0 + dataset.transform.d
        x2, y2 = x0 + dataset.transform.b, y0 + dataset.transform.e
        lon0, lat0 = converter.transform(x0, y0)
        lon1, lat1 = converter.transform(x1, y1)
        lon2, lat2 = converter.transform(x2, y2)
        dx = abs(geod.inv(lon0, lat0, lon1, lat1)[2])
        dy = abs(geod.inv(lon0, lat0, lon2, lat2)[2])
        if not all(math.isfinite(x) for x in (lon0, lat0, dx, dy)):
            raise ValueError("Nonfinite physical pixel estimate")
        estimates.append(
            {"location": label, "longitude": lon0, "latitude": lat0, "column_step_m": dx, "row_step_m": dy}
        )
    return {
        "method": "WGS84 ellipsoidal geodesic length of stored affine pixel vectors; approximate spatial spacing, not native footprint",
        "samples": estimates,
        "center_column_step_m": estimates[1]["column_step_m"],
        "center_row_step_m": estimates[1]["row_step_m"],
    }


def inspect_raster(path: str | Path, family: str | None = None) -> dict[str, Any]:
    """Read a raster header with explicit read-only mode and retain its evidence.

    ``readable`` concerns opening/reading metadata. Full pixel decoding is the
    statistics audit's responsibility and is not implied by this flag.
    """
    path = Path(path)
    record: dict[str, Any] = {
        "path": str(path),
        "filename": path.name,
        "family": family,
        "readable": False,
        "metadata_valid": False,
        "errors": [],
        "warnings": [],
    }
    logger = logging.getLogger("rasterio")
    handler = _RasterWarnings(record["warnings"])
    logger.addHandler(handler)
    try:
        with rasterio.open(path, "r") as dataset:
            transform = dataset.transform
            record.update(
                {
                    "readable": True,
                    "driver": dataset.driver,
                    "width": dataset.width,
                    "height": dataset.height,
                    "count": dataset.count,
                    "band_count": dataset.count,
                    "dtypes": list(dataset.dtypes),
                    "crs": dataset.crs.to_string() if dataset.crs else None,
                    "crs_wkt": dataset.crs.to_wkt() if dataset.crs else None,
                    "transform": [
                        json_number(x)
                        for x in (
                            transform.a,
                            transform.b,
                            transform.c,
                            transform.d,
                            transform.e,
                            transform.f,
                        )
                    ],
                    "bounds": [json_number(x) for x in dataset.bounds],
                    "pixel_width_crs_units": json_number(math.hypot(transform.a, transform.d)),
                    "pixel_height_crs_units": json_number(math.hypot(transform.b, transform.e)),
                    "nodata": json_number(dataset.nodata),
                    "nodatavals": [json_number(x) for x in dataset.nodatavals],
                    "descriptions": list(dataset.descriptions),
                    "units": list(dataset.units),
                    "scales": [json_number(x) for x in dataset.scales],
                    "offsets": [json_number(x) for x in dataset.offsets],
                    "mask_flags": [[flag.name for flag in flags] for flags in dataset.mask_flag_enums],
                    "color_interpretations": [value.name for value in dataset.colorinterp],
                    "compression": dataset.compression.value if dataset.compression else None,
                    "tiled": dataset.profile.get("tiled", False),
                    "block_shapes": [list(shape) for shape in dataset.block_shapes],
                    "tags": dataset.tags(),
                    "namespace_tags": {ns: dataset.tags(ns=ns) for ns in dataset.tag_namespaces()},
                    "band_tags": [dataset.tags(i) for i in dataset.indexes],
                    "band_namespace_tags": [
                        {ns: dataset.tags(i, ns=ns) for ns in dataset.tag_namespaces(i)}
                        for i in dataset.indexes
                    ],
                    "overviews": [dataset.overviews(i) for i in dataset.indexes],
                    "associated_files": dataset.files,
                    "orientation": {
                        "axis_aligned": transform.b == 0 and transform.d == 0,
                        "north_up": transform.b == 0 and transform.d == 0 and transform.e < 0,
                        "columns_increase_x": transform.a > 0,
                        "rows_decrease_y": transform.e < 0,
                        "column_vector": [transform.a, transform.d],
                        "row_vector": [transform.b, transform.e],
                        "top_left_corner": [transform.c, transform.f],
                    },
                }
            )
            record["errors"] = validate_geometry(record)
            if dataset.crs and not record["errors"]:
                crs = CRS.from_user_input(dataset.crs)
                record["crs_is_geographic"] = crs.is_geographic
                record["crs_axis_units"] = [axis.unit_name for axis in crs.axis_info]
                record["geographic_bounds"] = list(
                    transform_bounds(dataset.crs, "EPSG:4326", *dataset.bounds, densify_pts=21)
                )
                record["physical_pixel_size"] = _pixel_spacing(dataset, crs)
                record["errors"] = validate_geometry(record)
            geometry = {
                key: record.get(key)
                for key in ("width", "height", "count", "dtypes", "crs_wkt", "transform", "bounds")
            }
            record["geometry_signature"] = hashlib.sha256(
                json.dumps(geometry, sort_keys=True, allow_nan=False).encode()
            ).hexdigest()
            record["metadata_valid"] = not record["errors"]
    except (OSError, ValueError, TypeError, RuntimeError, ArithmeticError, RasterioError) as exc:
        record["errors"].append(f"{type(exc).__name__}: {exc}")
        record["metadata_valid"] = False
    finally:
        logger.removeHandler(handler)
    return _strict_json_value(record)


def summarize_family(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare every file; equality refers to stored headers, not sensor support."""
    opened = [record for record in records if record.get("readable") and "width" in record]

    def variants(key: str) -> list[dict[str, Any]]:
        counts = Counter(json.dumps(record.get(key), sort_keys=True, allow_nan=False) for record in opened)
        return [{"value": json.loads(value), "file_count": count} for value, count in sorted(counts.items())]

    signatures = Counter(record.get("geometry_signature") for record in opened)
    return {
        "file_count": len(records),
        "metadata_readable_count": sum(bool(record.get("readable")) for record in records),
        "metadata_valid_count": sum(bool(record.get("metadata_valid")) for record in records),
        "all_metadata_valid": bool(records) and all(record.get("metadata_valid") for record in records),
        "exact_geometry_consistent": bool(opened)
        and len(signatures) == 1
        and len(opened) == len(records)
        and all(record.get("metadata_valid") for record in records),
        "geometry_variant_count": len(signatures),
        "geometry_signature_counts": dict(signatures),
        "variants": {
            key: variants(key)
            for key in (
                "width",
                "height",
                "count",
                "dtypes",
                "crs",
                "transform",
                "bounds",
                "descriptions",
                "units",
                "scales",
                "offsets",
                "nodatavals",
                "compression",
                "tiled",
                "mask_flags",
            )
        },
        "invalid_files": [
            {"filename": record.get("filename"), "errors": record.get("errors", [])}
            for record in records
            if not record.get("metadata_valid")
        ],
        "files_with_warnings": sum(bool(record.get("warnings")) for record in records),
        "support_limitation": "Consistent exported grids do not establish original S5P footprint polygons, resampling kernel, QA filtering, units, or retrieval provenance.",
    }
