"""Compare raster extents without reading, resampling, or reprojecting pixels."""

from __future__ import annotations

import math
from typing import Any

from pyproj import CRS, Geod


def bounds_intersection(left: list[float], right: list[float]) -> list[float] | None:
    """Intersect [west, south, east, north]; touching edges have zero area."""
    intersection = [
        max(left[0], right[0]),
        max(left[1], right[1]),
        min(left[2], right[2]),
        min(left[3], right[3]),
    ]
    if intersection[0] >= intersection[2] or intersection[1] >= intersection[3]:
        return None
    return intersection


def _area(bounds: list[float]) -> float:
    west, south, east, north = bounds
    # Densifying latitude edges avoids treating long parallel edges as geodesics.
    steps = 32
    bottom = [(west + (east - west) * i / steps, south) for i in range(steps + 1)]
    top = [(east - (east - west) * i / steps, north) for i in range(steps + 1)]
    ring = bottom + top
    return abs(Geod(ellps="WGS84").polygon_area_perimeter([p[0] for p in ring], [p[1] for p in ring])[0])


def compare_alignment(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    """Audit geographic envelopes and common-CRS affine compatibility.

    PASS means common CRS, positive geographic intersection and compatible
    orientation. It does not require identical coarse/fine grids. Rotated or
    reprojected envelopes are reported as insufficient for an exact footprint
    overlap decision. This is deliberately not a Phase-1 overlap operator W.
    """
    result: dict[str, Any] = {
        "first_file": first.get("filename"),
        "second_file": second.get("filename"),
        "status": "FAIL",
        "errors": [],
    }
    if not first.get("metadata_valid") or not second.get("metadata_valid"):
        result["errors"].append("invalid_source_metadata")
        return result
    crs_first = CRS.from_user_input(first["crs"])
    crs_second = CRS.from_user_input(second["crs"])
    result["crs_equal"] = crs_first.equals(crs_second, ignore_axis_order=True)
    a, b = first["geographic_bounds"], second["geographic_bounds"]
    intersection = bounds_intersection(a, b)
    result.update(
        {
            "first_geographic_bounds": a,
            "second_geographic_bounds": b,
            "geographic_intersection": intersection,
            "geographic_bounds_overlap": intersection is not None,
            "extent_difference_degrees_second_minus_first": [b[i] - a[i] for i in range(4)],
            "geographic_envelope_area_m2_first": _area(a),
            "geographic_envelope_area_m2_second": _area(b),
            "geographic_intersection_area_m2": _area(intersection) if intersection else 0.0,
            "same_dimensions": first["width"] == second["width"] and first["height"] == second["height"],
            "same_transform": first["transform"] == second["transform"],
            "first_orientation": first["orientation"],
            "second_orientation": second["orientation"],
            "limitation": "Envelope diagnostics concern stored raster grids, not native sensor footprints. Different coarse/fine dimensions and pixel origins do not alone imply misalignment.",
        }
    )
    result["first_coverage_fraction"] = (
        result["geographic_intersection_area_m2"] / result["geographic_envelope_area_m2_first"]
    )
    result["second_coverage_fraction"] = (
        result["geographic_intersection_area_m2"] / result["geographic_envelope_area_m2_second"]
    )
    orientation = all(
        record["orientation"]["axis_aligned"]
        and record["orientation"]["north_up"]
        and record["orientation"]["columns_increase_x"]
        for record in (first, second)
    )
    result["both_north_up_east_right"] = orientation
    result["envelope_is_exact_stored_footprint"] = (
        orientation and crs_first.is_geographic and crs_second.is_geographic
    )
    if result["crs_equal"]:
        t1, t2 = first["transform"], second["transform"]
        result["origin_difference_crs_units_second_minus_first"] = [t2[2] - t1[2], t2[5] - t1[5]]
        result["column_spacing_ratio_second_over_first"] = (
            second["pixel_width_crs_units"] / first["pixel_width_crs_units"]
        )
        result["row_spacing_ratio_second_over_first"] = (
            second["pixel_height_crs_units"] / first["pixel_height_crs_units"]
        )
        if orientation:
            col_offset = (t2[2] - t1[2]) / t1[0]
            row_offset = (t2[5] - t1[5]) / t1[4]
            result["second_origin_in_first_pixel_coordinates"] = [col_offset, row_offset]
            result["origins_aligned_to_first_grid"] = all(
                math.isclose(v, round(v), abs_tol=1e-7) for v in (col_offset, row_offset)
            )
            result["integer_grid_spacing_ratio"] = all(
                math.isclose(result[k], round(result[k]), abs_tol=1e-7)
                for k in ("column_spacing_ratio_second_over_first", "row_spacing_ratio_second_over_first")
            )
    else:
        result["errors"].append("different_crs_requires_explicit_later_mapping")
    if intersection is None:
        result["errors"].append("no_positive_geographic_overlap")
    if not orientation:
        result["errors"].append("orientation_requires_explicit_footprint_review")
    if not result["envelope_is_exact_stored_footprint"]:
        result["errors"].append("geographic_envelope_is_not_exact_footprint")
    result["status"] = "PASS" if not result["errors"] else "FAIL"
    return result
