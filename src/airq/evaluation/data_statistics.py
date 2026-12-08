"""Exact valid-pixel archive statistics; temporary buffers stay outside raw data.

These are descriptive audit statistics, never fitted model normalization.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from scipy import stats

from airq.data.masks import mask_counts, validity_mask


def describe_valid(values):
    x = np.asarray(values)
    if x.size == 0:
        return {
            k: None
            for k in (
                "min",
                "p01",
                "p05",
                "p25",
                "median",
                "mean",
                "p75",
                "p95",
                "p99",
                "max",
                "std",
                "IQR",
                "skewness",
                "kurtosis_excess",
            )
        }
    if not np.isfinite(x).all():
        raise ValueError("Statistics require only finite, valid values")
    q = np.percentile(x, [0, 1, 5, 25, 50, 75, 95, 99, 100])
    result = dict(zip(["min", "p01", "p05", "p25", "median", "p75", "p95", "p99", "max"], map(float, q)))
    result.update(
        mean=float(np.mean(x, dtype=np.float64)),
        std=float(np.std(x, dtype=np.float64)),
        IQR=float(q[5] - q[3]),
    )
    if q[0] == q[-1]:
        result.update(skewness=None, kurtosis_excess=None)
    else:
        # Unbiased sample moment estimators; kurtosis uses Fisher/excess convention.
        result.update(
            skewness=float(stats.skew(x, bias=False)),
            kurtosis_excess=float(stats.kurtosis(x, fisher=True, bias=False)),
        )
    return result


def spatial_structure(values, valid):
    """Per-scene lag-one diagnostics use only pairs with two valid endpoints."""
    x = np.asarray(values, dtype=np.float64)
    v = x[valid]
    result = {"valid_count": int(v.size), "unique_count": int(np.unique(v).size)}
    result["unique_fraction"] = float(result["unique_count"] / v.size) if v.size else None
    for axis, a, b, m in (
        ("horizontal", x[:, :-1], x[:, 1:], valid[:, :-1] & valid[:, 1:]),
        ("vertical", x[:-1], x[1:], valid[:-1] & valid[1:]),
    ):
        left, right = a[m], b[m]
        result[f"{axis}_pairs"] = int(left.size)
        result[f"{axis}_repeat_fraction"] = float(np.mean(left == right)) if left.size else None
        result[f"{axis}_lag1_pearson"] = (
            float(np.corrcoef(left, right)[0, 1])
            if left.size > 1 and np.std(left) > 0 and np.std(right) > 0
            else None
        )
    return result


def scan_statistics(
    paths_by_family, scratch_root, raw_root, channel_assumptions=None, aggregate_paths=None, progress=print
):
    """Read every pixel, gather exact distributions using disk-backed valid buffers."""
    raw_root, scratch_root = Path(raw_root).resolve(), Path(scratch_root).resolve()
    if scratch_root == raw_root or scratch_root.is_relative_to(raw_root):
        raise ValueError("Audit scratch output cannot be inside raw data")
    scratch_root.mkdir(parents=True, exist_ok=True)
    channels, scene_counts, structure, failures, histograms = [], [], [], [], {}
    with TemporaryDirectory(prefix="phase0_stats_", dir=scratch_root) as temp:
        totals, buffers, labels, provenance, units = {}, {}, {}, {}, {}
        for family, paths in paths_by_family.items():
            for number, path in enumerate(paths, 1):
                aggregate = aggregate_paths is None or str(Path(path).resolve()) in aggregate_paths
                try:
                    with rasterio.open(path, "r") as ds:
                        # Decode the entire scene before adding any band to archive statistics.
                        # A corrupt later band must not leave earlier bands partially counted.
                        scene_values, scene_masks = ds.read(), ds.read_masks()
                        for band in ds.indexes:
                            values, raster_mask = scene_values[band - 1], scene_masks[band - 1]
                            nodata = ds.nodatavals[band - 1]
                            valid = validity_mask(values, nodata, raster_mask)
                            counts = mask_counts(values, nodata, raster_mask)
                            key = (family, band)
                            if key not in buffers:
                                buffers[key] = Path(temp) / f"{family}_{band}.bin"
                                totals[key] = {k: 0 for k in counts}
                                # File descriptions are evidence; unidentified channels remain unidentified.
                                assumed = (channel_assumptions or {}).get(family, [])
                                label = assumed[band - 1] if len(assumed) >= band else f"band_{band}"
                                labels[key] = ds.descriptions[band - 1] or label
                                provenance[key] = (
                                    "file-metadata-derived"
                                    if ds.descriptions[band - 1]
                                    else "document-derived provisional"
                                    if len(assumed) >= band
                                    else "unresolved"
                                )
                                units[key] = ds.units[band - 1]
                            if aggregate:
                                for k, value in counts.items():
                                    totals[key][k] += value
                                with buffers[key].open("ab") as stream:
                                    np.asarray(values[valid], dtype=np.float64).tofile(stream)
                            scene = {
                                "family": family,
                                "filename": Path(path).name,
                                "band": band,
                                "channel": labels[key],
                                "included_in_archive_statistics": aggregate,
                                **counts,
                            }
                            finite_values = values[valid]
                            scene.update(
                                min=float(finite_values.min()) if finite_values.size else None,
                                max=float(finite_values.max()) if finite_values.size else None,
                            )
                            if labels[key].upper() in {"NDVI", "NDBI", "NDMI"}:
                                scene["outside_index_range_count"] = int(
                                    np.count_nonzero((finite_values < -1) | (finite_values > 1))
                                )
                            elif labels[key].upper().startswith("B"):
                                scene["outside_unit_reflectance_range_count"] = int(
                                    np.count_nonzero((finite_values < 0) | (finite_values > 1))
                                )
                            scene_counts.append(scene)
                            if family == "s5p":
                                structure.append(
                                    {
                                        "filename": Path(path).name,
                                        "band": band,
                                        "channel": labels[key],
                                        "included_in_archive_statistics": aggregate,
                                        **spatial_structure(values, valid),
                                    }
                                )
                except (rasterio.errors.RasterioError, OSError, ValueError) as error:
                    failures.append({"path": str(path), "error": str(error)})
                if number % 40 == 0 or number == len(paths):
                    progress(f"Numeric audit {family}: {number}/{len(paths)} rasters")
        for key, buffer in buffers.items():
            family, band = key
            total = totals[key]
            values = np.memmap(buffer, mode="r", dtype=np.float64) if total["valid"] else np.array([])
            row = {
                "family": family,
                "band": band,
                "channel": labels[key],
                "channel_provenance": provenance[key],
                "unit_metadata": units[key],
                **total,
                **describe_valid(values),
            }
            for k, v in total.items():
                if k != "total":
                    row[f"{k}_fraction"] = v / total["total"] if total["total"] else None
            row["valid_zero_fraction_of_valid"] = (
                total["valid_zero"] / total["valid"] if total["valid"] else None
            )
            label = labels[key].upper()
            if label in {"NDVI", "NDBI", "NDMI"}:
                row["outside_index_range_count"] = int(np.count_nonzero((values < -1) | (values > 1)))
            if label in {"B2", "B3", "B4", "B5", "B6", "B7", "B8", "B11", "B12"}:
                row["outside_unit_reflectance_range_count"] = int(
                    np.count_nonzero((values < 0) | (values > 1))
                )
            if values.size:
                counts, edges = np.histogram(values, bins=100)
                # Sign-preserving logarithmic axis accommodates negative retrievals.
                linthresh = max(float(np.percentile(np.abs(values), 50)) * 0.01, 1e-12)
                transformed = np.sign(values) * np.log10(1 + np.abs(values) / linthresh)
                log_counts, log_edges = np.histogram(transformed, bins=100)
                histograms[f"{family}_{band}"] = {
                    "family": family,
                    "channel": labels[key],
                    "linear_counts": counts.tolist(),
                    "linear_edges": edges.tolist(),
                    "signed_log_counts": log_counts.tolist(),
                    "signed_log_edges": log_edges.tolist(),
                    "linthresh": linthresh,
                }
                del transformed
            channels.append(row)
            del values
            progress(f"Exact statistics: {family} band {band} ({total['valid']} valid pixels)")
    return {
        "channels": channels,
        "scene_counts": scene_counts,
        "spatial_structure": structure,
        "range_diagnostics": [
            row
            for row in scene_counts
            if row.get("outside_index_range_count", 0)
            or row.get("outside_unit_reflectance_range_count", 0)
            or not row["valid"]
        ],
        "read_failures": failures,
        "histograms": histograms,
        "statistics_scope": "All manifest-valid present rasters counted once; unreferenced aliases decoded separately but excluded from aggregate distributions. Descriptive only; forbidden as model normalization",
        "validity_policy": "finite AND raster mask nonzero AND not explicit nodata; zero and negative retained",
        "quantiles": "Exact NumPy linear percentiles over all numerically valid pixels",
        "physical_validity": "Numeric mask does not establish source retrieval QA or physical validity",
    }
