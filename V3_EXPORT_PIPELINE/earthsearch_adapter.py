"""Import a validated Earth Search tile as a separate sampled optical branch."""

import argparse
from datetime import timedelta
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine

from .contract import OFF_DOMAIN, UNATTRIBUTED_GAP, VALID, read_json, utc
from .verify import check_arrays, digest

EARTHSEARCH_FIELDS = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B11", "B12", "NDVI", "NDBI", "NDMI")
SOURCE_KEYS = ("blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "swir16", "swir22", "scl")
CORE_FIELDS = ("B2", "B3", "B4", "B8", "B11", "B12", "NDVI", "NDBI", "NDMI")
SUPPORT_FILES = ("values", "valid_samples", "scene_count", "clear_fraction", "clear_samples", "covered_samples")
PRODUCT = "EARTHSEARCH_SAMPLED_OPTICAL_PILOT_V1"


def validate_sources(manifest, items, row, config):
    settings = manifest["settings"]
    start, end, issue = (utc(row[k]) for k in ("start", "end", "issue"))
    lag = config["s2"]["latency_assumption_days"]
    if ((start, end, issue) != tuple(utc(settings[k]) for k in
            ("start_inclusive", "end_exclusive", "issue_time")) or
            settings["latency_days"] != lag or not start < end == issue-timedelta(days=lag)):
        raise ValueError("Earth Search temporal window differs from the sealed V3 issue")
    if (settings["truncated_scene_set"] or settings["processed_scene_count"] != len(items) or
            settings["query_scene_count"] != len(items) or not items or len(items) > 65535):
        raise ValueError("Complete eligible source inventory required")
    if (settings["scl_clear"] != config["s2"]["scl_classes"] or settings["analysis_resolution_m"] != 60 or
            settings["cloud_max_percent"] != 100):
        raise ValueError("Unexpected Earth Search sampling or quality settings")
    lookup = {item["id"]: item for item in items}
    refs = manifest["source_items"]
    if len(refs) != len(items) or len(lookup) != len(items) or {r["id"] for r in refs} != lookup.keys():
        raise ValueError("Manifest and STAC source inventories differ")
    groups = set()
    for ref in refs:
        item = lookup[ref["id"]]
        p = item["properties"]
        acquire, generation = utc(p["datetime"]), utc(p["s2:generation_time"])
        if not (start <= acquire < end and acquire <= generation <= issue and ref["datetime"] == p["datetime"]):
            raise ValueError("STAC item has out-of-window acquisition or generation")
        product = p["s2:product_uri"].split("_")
        group = tuple(product[i] for i in (0, 2, 4, 5))
        if group in groups or item["collection"] != manifest["collection"]:
            raise ValueError("Duplicate acquisition version or mismatched STAC collection")
        groups.add(group)
        if set(ref["assets"]) != set(SOURCE_KEYS):
            raise ValueError("Expected all nine reflectance assets and SCL")
        for key, meta in ref["assets"].items():
            asset = item["assets"][key]
            if meta != {name: asset.get(name) for name in ("href", "raster:bands")}:
                raise ValueError(f"Manifest and STAC radiometry/asset metadata differ for {key}")


def cell_window(grid, parent):
    affine, parent_affine = (Affine(*spec["transform"]) for spec in (grid, parent))
    col, row = (~parent_affine) * (affine.c, affine.f)
    c, r = round(col), round(row)
    h, w = grid["height"], grid["width"]
    if (grid["crs"] != parent["crs"] or affine != parent_affine * Affine.translation(c, r) or
            not (0 <= r < r+h <= parent["height"] and 0 <= c < c+w <= parent["width"]) or
            (h,w)==(parent["height"],parent["width"])):
        raise ValueError("Expected an exact bounded subwindow of the sealed V3 grid")
    return r, c


def load_tile(tile, manifest, domain):
    hashes_path = tile / "checksums.sha256.json"
    hashes = read_json(hashes_path)
    expected = {key: f"s2_{key}.tif" for key in SUPPORT_FILES}
    if (manifest["outputs"] != expected or set(hashes) != {"s2_manifest.json", *expected.values()} or
            manifest["band_names"] != list(EARTHSEARCH_FIELDS)):
        raise ValueError("Earth Search file or band schema changed")
    for file, checksum in hashes.items():
        if digest(tile / file) != checksum:
            raise ValueError(f"Earth Search payload checksum mismatch: {file}")
    grid = manifest["grid"]
    result = {}
    for key, filename in expected.items():
        with rasterio.open(tile / filename) as src:
            if (src.shape != domain.shape or str(src.crs) != grid["crs"] or
                    src.transform != Affine(*grid["transform"])):
                raise ValueError(f"Unexpected Earth Search grid: {filename}")
            multi = key in ("values", "valid_samples")
            if multi and src.descriptions != EARTHSEARCH_FIELDS:
                raise ValueError(f"Unexpected Earth Search field ordering: {filename}")
            if not multi and src.count != 1:
                raise ValueError(f"Expected one support band: {filename}")
            result[key] = src.read() if multi else src.read(1)
    return result


def adapt(run, tile, stac, field_counts, out):
    """Keep estimator-specific counts and lineage in a sidecar. Write a tile only."""
    manifest = read_json(tile / "s2_manifest.json")
    if (manifest["status"] != "EXPLORATORY_S2_PILOT_OUTPUT" or
            manifest["collection"] != "sentinel-2-l2a"):
        raise ValueError("Expected a complete exploratory Earth Search COG export")
    plan = read_json(run / "plan.json")
    config_path = run / "source_snapshot/pilot.json"
    if (digest(config_path) != plan["config_sha256"] or
            digest(run / "domain.npy") != plan["domain_sha256"] or plan["final_access"]):
        raise ValueError("Pilot configuration or domain does not match the sealed V3 plan")
    config = read_json(config_path)
    issue = utc(manifest["settings"]["issue_time"])
    [row] = [r for r in plan["planned"] if r["kind"] == "s2" and utc(r["issue"]) == issue]
    items = read_json(stac)["features"]
    validate_sources(manifest, items, row, config)
    grid = manifest["grid"]
    r, c = cell_window(grid, plan["grid"])
    bitmap = np.load(run / "domain.npy", allow_pickle=False)
    h, w = grid["height"], grid["width"]
    domain = bitmap[r:r+h, c:c+w]
    arrays = load_tile(tile, manifest, domain)
    values, samples = arrays["values"], arrays["valid_samples"]
    scenes, covered, clear = (arrays[name] for name in ("scene_count", "covered_samples", "clear_samples"))
    fraction = np.divide(clear, covered, out=np.full(clear.shape, np.nan, np.float32), where=covered > 0)
    with np.load(field_counts, allow_pickle=False) as replay:
        counts = replay["contributor_count"]
        if (replay["source_checksum_manifest"].item() != digest(tile / "checksums.sha256.json") or
                replay["fields"].tolist() != list(EARTHSEARCH_FIELDS) or counts.dtype != np.uint16 or
                counts.shape != values.shape):
            raise ValueError("Per-field contributor replay does not match the tile")
    if (values.dtype != np.float32 or samples.dtype != np.uint32 or scenes.dtype != np.uint16 or
            np.any((samples > 0) != np.isfinite(values)) or np.any((counts > 0) != (samples > 0)) or
            np.any(counts > scenes) or np.any(scenes > len(items)) or np.any(counts > samples) or
            np.any(samples > clear) or np.any(clear > covered) or
            not np.allclose(fraction, arrays["clear_fraction"], equal_nan=True)):
        raise ValueError("Invalid or inconsistent Earth Search sample/scene support")
    # The V3 domain is fixed by the 5 km cell center. Edge samples are restricted separately by SCL/AOI.
    indices = [EARTHSEARCH_FIELDS.index(field) for field in CORE_FIELDS]
    counts = np.where(domain[None], counts[indices], np.uint16(0))
    valid = counts > 0
    values = np.where(valid, values[indices], np.float32(np.nan))
    status = np.where(domain[None], np.where(valid, VALID, UNATTRIBUTED_GAP), OFF_DOMAIN).astype(np.uint8)
    raw_support = {k: arrays[k] for k in SUPPORT_FILES if k not in ("values", "valid_samples")}
    raw_support["sample_count"] = np.where(domain[None], samples[indices], np.uint32(0))
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "arrays.npz", values=values, valid=valid, contributor_count=counts, status=status)
    np.savez_compressed(out / "sample_support.npz", **raw_support)
    with np.load(out / "arrays.npz", allow_pickle=False) as stored:
        check_arrays(stored, domain.shape, domain, CORE_FIELDS, len(items), len(items))
    record = dict(science_status=PRODUCT, statewide_complete=False,
                  version=f"{plan['version']}-earthsearch-sampled-v1", grid=grid, source_collection=manifest["collection"],
                  row_offset=r, col_offset=c, start=row["start"], end=row["end"], issue=row["issue"],
                  fields=list(CORE_FIELDS), units=dict.fromkeys(CORE_FIELDS, "1"),
                  contributor_definition="Unique retained STAC granule products with at least one valid 60 m sample for the field",
                  aggregation=manifest["aggregation"], publication_verified=False, operational_use=False,
                  plan_sha256=digest(run / "plan.json"), source_checksums_sha256=digest(tile / "checksums.sha256.json"),
                  stac_items_sha256=digest(stac), replay_sha256=digest(field_counts),
                  arrays_sha256=digest(out / "arrays.npz"), sample_support_sha256=digest(out / "sample_support.npz"),
                  sources=[dict(id=i["id"], properties=i["properties"], assets=i["assets"]) for i in items])
    with (out / "record.json").open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2, allow_nan=False)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for argument in ("v3-run", "tile", "stac", "field-counts", "out"):
        p.add_argument(f"--{argument}", type=Path, required=True)
    args = p.parse_args()
    result = adapt(args.v3_run, args.tile, args.stac, args.field_counts, args.out)
    print(f"{result['science_status']}: {len(result['sources'])} sources, {args.out}")
