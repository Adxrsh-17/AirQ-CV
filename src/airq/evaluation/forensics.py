"""Additional Phase 0 evidence for noncanonical files and finite zero ambiguity."""

import hashlib
import re
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio

from airq.data.masks import validity_mask
from airq.evaluation.data_statistics import describe_valid


def classify_extras(inventory, manifest, metadata, raw_root):
    referenced = {r[f"{m}_relative_path"] for r in manifest["rows"] for m in ["s2", "s5p"]}
    records = inventory["records"]
    result = []
    for record in records:
        if record["relative_path"] in referenced:
            continue
        matches = [
            r["relative_path"]
            for r in records
            if r["relative_path"] in referenced and r["sha256"] == record["sha256"]
        ]
        canonical_name = re.sub(r"^test_", "", record["filename"])
        counterpart = next((r for r in records if r["filename"] == canonical_name), None)
        header = next(r for r in metadata if r["filename"] == record["filename"])
        distributions = []
        with rasterio.open(Path(raw_root) / record["relative_path"], "r") as ds:
            for band in ds.indexes:
                values = ds.read(band)
                mask = validity_mask(values, ds.nodatavals[band - 1], ds.read_masks(band))
                distributions.append(
                    {"band": band, "valid_count": int(mask.sum()), **describe_valid(values[mask])}
                )
        result.append(
            {
                **record,
                "classification": "duplicate" if matches else "unknown_provenance",
                "production_hash_matches": matches,
                "equivalent_production_file": counterpart["relative_path"] if counterpart else None,
                "equivalent_production_sha256": counterpart["sha256"] if counterpart else None,
                "date_exists_in_manifest": bool(
                    counterpart and any(r["date"] == counterpart["date"] for r in manifest["rows"])
                ),
                "metadata": header,
                "channel_statistics": distributions,
                "included_in_forecasting": False,
                "decision": "Preserve raw; exclude alias from canonical counts, distributions and all forecast histories/targets.",
                "provenance_limit": "test_ prefix suggests test use; creator, manual generation and purpose are not established by filenames or file timestamps.",
            }
        )
    return result


def zero_spatial_counts(values, valid):
    """Count zeros at image borders and beside invalid cells without wraparound."""
    values, valid = np.asarray(values), np.asarray(valid, dtype=bool)
    if values.ndim != 2 or values.shape != valid.shape:
        raise ValueError("A matching two-dimensional value/mask pair is required")
    zeros = valid & (values == 0)
    border = np.zeros(values.shape, bool)
    border[[0, -1], :] = True
    border[:, [0, -1]] = True
    near_invalid = np.zeros(values.shape, bool)
    neighbor_values = []
    for a, b, ma, mb in (
        (values[:, :-1], values[:, 1:], valid[:, :-1], valid[:, 1:]),
        (values[:, 1:], values[:, :-1], valid[:, 1:], valid[:, :-1]),
        (values[:-1], values[1:], valid[:-1], valid[1:]),
        (values[1:], values[:-1], valid[1:], valid[:-1]),
    ):
        neighbors = b[(a == 0) & ma & mb & (b > 0)]
        neighbor_values.extend(map(float, neighbors))
    near_invalid[:, :-1] |= ~valid[:, 1:]
    near_invalid[:, 1:] |= ~valid[:, :-1]
    near_invalid[:-1] |= ~valid[1:]
    near_invalid[1:] |= ~valid[:-1]
    return {
        "zero_count": int(zeros.sum()),
        "valid_count": int(valid.sum()),
        "border_zero_count": int((zeros & border).sum()),
        "border_valid_count": int((valid & border).sum()),
        "interior_zero_count": int((zeros & ~border).sum()),
        "interior_valid_count": int((valid & ~border).sum()),
        "zero_adjacent_to_invalid_count": int((zeros & near_invalid).sum()),
        "valid_adjacent_to_invalid_count": int((valid & near_invalid).sum()),
        "zero_to_positive_neighbor_pairs": len(neighbor_values),
        "positive_neighbor_values": neighbor_values,
    }


def audit_zero_semantics(manifest_rows, raw_root, labels):
    """Full canonical S5P archive, descriptive evidence without inferring an ocean mask."""
    totals, spatial, scene_rows, positive_neighbors = {}, {}, [], {}
    joint = Counter()
    mask_patterns = Counter()
    masks_equal_across_pollutants = True
    for row in manifest_rows:
        if not row["manifest_valid"] or not row["s5p_exists"]:
            continue
        with rasterio.open(Path(raw_root) / row["s5p_relative_path"], "r") as ds:
            values = ds.read()
            masks = np.stack(
                [validity_mask(values[b - 1], ds.nodatavals[b - 1], ds.read_masks(b)) for b in ds.indexes]
            )
            masks_equal_across_pollutants &= bool(np.all(masks == masks[0]))
            mask_patterns[np.packbits(masks).tobytes().hex()] += 1
            for band in ds.indexes:
                x, valid = values[band - 1], masks[band - 1]
                counts = zero_spatial_counts(x, valid)
                neighbors = counts.pop("positive_neighbor_values")
                if band not in totals:
                    totals[band] = Counter()
                    spatial[band] = {
                        "zero": np.zeros(x.shape, np.int64),
                        "valid": np.zeros(x.shape, np.int64),
                    }
                    positive_neighbors[band] = []
                totals[band].update(counts)
                positive_neighbors[band].extend(neighbors)
                spatial[band]["zero"] += valid & (x == 0)
                spatial[band]["valid"] += valid
                scene_rows.append(
                    {
                        "date": row["date"],
                        "band": band,
                        "channel": labels[band - 1],
                        "s2_cloud_gap": row["s2_status"] == "cloud_gap",
                        **counts,
                    }
                )
            common = masks.all(axis=0)
            joint["common_valid_cells"] += int(common.sum())
            joint["all_pollutants_zero_cells"] += int((common & (values == 0).all(axis=0)).sum())
    channels = []
    for band, counts in totals.items():
        cells = spatial[band]
        groups = {}
        for cloud_gap in [False, True]:
            members = [r for r in scene_rows if r["band"] == band and r["s2_cloud_gap"] == cloud_gap]
            zero, valid = sum(r["zero_count"] for r in members), sum(r["valid_count"] for r in members)
            groups[str(cloud_gap)] = {
                "scenes": len(members),
                "zero_count": zero,
                "valid_count": valid,
                "zero_fraction_of_valid": zero / valid if valid else None,
            }
        channels.append(
            {
                "band": band,
                "channel": labels[band - 1],
                **dict(counts),
                "zero_fraction_of_valid": counts["zero_count"] / counts["valid_count"],
                "border_zero_fraction_of_valid": counts["border_zero_count"] / counts["border_valid_count"]
                if counts["border_valid_count"]
                else None,
                "interior_zero_fraction_of_valid": counts["interior_zero_count"]
                / counts["interior_valid_count"]
                if counts["interior_valid_count"]
                else None,
                "cells_ever_valid": int((cells["valid"] > 0).sum()),
                "cells_always_zero_when_valid": int(
                    ((cells["valid"] > 0) & (cells["zero"] == cells["valid"])).sum()
                ),
                "positive_neighbor_statistics": describe_valid(np.asarray(positive_neighbors[band])),
                "by_s2_cloud_gap": groups,
                "interpretation": "mixed/ambiguous",
                "status": "UNRESOLVED",
                "safest_later_handling": "Preserve values and numeric validity. Add a separate zero-ambiguity flag; recover source QA/clipping/units before supervised use. Do not silently drop zeros or label them true physical absence. A future documented sensitivity analysis may compare policies within training/validation only.",
            }
        )
    return {
        "channels": channels,
        "scene_rows": scene_rows,
        "joint_zero_counts": dict(joint),
        "distinct_numeric_mask_patterns": len(mask_patterns),
        "mask_pattern_scene_counts": list(mask_patterns.values()),
        "masks_equal_across_pollutants_every_scene": masks_equal_across_pollutants,
        "maps": {
            str(k): {name: array.tolist() for name, array in maps.items()} for k, maps in spatial.items()
        },
        "limitation": "No independent ocean/land, cloud-QA, swath, or retrieval-quality masks are supplied. Location and S2 cloud-gap association cannot identify cause. Fixed edges are measured, never labelled ocean from appearance.",
    }


def s5p_tail_diagnostics(manifest_rows, raw_root, labels):
    """Small coarse archive permits exact tail-mass and cross-date content checks."""
    channels, digests = {}, {}
    for row in manifest_rows:
        if not row["manifest_valid"] or not row["s5p_exists"]:
            continue
        with rasterio.open(Path(raw_root) / row["s5p_relative_path"], "r") as ds:
            for band in ds.indexes:
                x = ds.read(band)
                valid = validity_mask(x, ds.nodatavals[band - 1], ds.read_masks(band))
                channels.setdefault(band, []).append(x[valid].astype(np.float64))
                digest = hashlib.sha256(x.tobytes() + valid.tobytes()).hexdigest()
                digests.setdefault(band, {}).setdefault(digest, []).append(row["date"])
    result = []
    for band, chunks in channels.items():
        x = np.concatenate(chunks)
        threshold = float(np.percentile(x, 99))
        mass = np.sum(x)
        result.append(
            {
                "band": band,
                "channel": labels[band - 1],
                "p99": threshold,
                "count_strictly_above_p99": int((x > threshold).sum()),
                "top_tail_fraction_of_sum": float(x[x > threshold].sum() / mass) if mass else None,
                "single_max_fraction_of_sum": float(x.max() / mass) if mass else None,
                "positive_only_sensitivity": describe_valid(x[x > 0]),
                "exact_same_band_content_across_dates": [
                    dates for dates in digests[band].values() if len(dates) > 1
                ],
                "scope": "Descriptive sensitivity only. Positive-only statistics do not approve masking zero.",
            }
        )
    return result
