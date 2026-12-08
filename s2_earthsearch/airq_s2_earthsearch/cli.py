"""CLI for a bounded, cost-free (local compute) Sentinel-2 COG pilot."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import logging
from pathlib import Path
import sys

from .pipeline import (Grid, DEFAULT_SCL_CLEAR, API_URL, COLLECTION,
                       composite, filter_items, stac_search, utc_date,
                       write_outputs, OUTPUT_NAMES)

LOG = logging.getLogger(__name__)


def cli_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AirQ-Astra Sentinel-2 Earth Search local pilot")
    sub = p.add_subparsers(dest="command", required=True)
    scan = sub.add_parser("inspect", help="Find candidate existing rasters/configs in workspace")
    scan.add_argument("--root", required=True, type=Path)
    scan.add_argument("--limit", type=int, default=80)

    check = sub.add_parser("validate", help="Check generated pilot rasters and hashes offline")
    check.add_argument("--out", required=True, type=Path)

    pilot = sub.add_parser("pilot", help="STAC discovery and optional bounded COG processing")
    geo = pilot.add_mutually_exclusive_group(required=True)
    geo.add_argument("--template", type=Path, help="Verified S5P/ERA5 V3 reference GeoTIFF")
    geo.add_argument("--grid-json", type=Path, help="Verified V3 CRS/affine/shape specification")
    pilot.add_argument("--bbox", type=float, nargs=4, required=True,
                       metavar=("WEST", "SOUTH", "EAST", "NORTH"),
                       help="Small geographic pilot AOI in EPSG:4326")
    pilot.add_argument("--aoi-geojson", type=Path,
                       help="Optional study-boundary GeoJSON; bbox otherwise defines spatial subset")
    pilot.add_argument("--start", required=True, help="Acquisition window start UTC, inclusive")
    pilot.add_argument("--end", required=True, help="Acquisition window end UTC, exclusive")
    pilot.add_argument("--issue-time", help="Forecast issue time UTC (default: --end)")
    pilot.add_argument("--latency-days", type=float, default=0.0,
                       help="Conservative acquisition-to-availability lag (default 0, retrospective only)")
    pilot.add_argument("--cloud-max", type=float, default=100.0,
                       help="Scene-level cloud-cover threshold (0..100); independent of pixel SCL")
    pilot.add_argument("--analysis-m", type=int, default=60,
                       help="Intermediate nearest-sample grid resolution in metres (default 60)")
    pilot.add_argument("--tile-pixels", type=int, default=3,
                       help="Coarse-grid cells per local processing tile side (default 3)")
    pilot.add_argument("--scl-clear", nargs="+", type=int, default=list(DEFAULT_SCL_CLEAR),
                       help="Explicit acceptable SCL classes (default: 4 5 6)")
    pilot.add_argument("--max-scenes", type=int, default=0,
                       help="If >0, process first N only; output is flagged INCOMPLETE")
    pilot.add_argument("--items-json", type=Path,
                       help="Optional saved STAC FeatureCollection/list (skip network discovery)")
    pilot.add_argument("--save-items", type=Path,
                       help="Optional save discovered STAC FeatureCollection to replay later")
    pilot.add_argument("--out", required=True, type=Path)
    pilot.add_argument("--dry-run", action="store_true",
                       help="Discover/validate STAC metadata without opening image assets")
    pilot.add_argument("--allow-large-aoi", action="store_true",
                       help="Override pilot-only 0.5 degree bbox limit (not recommended)")
    pilot.add_argument("--verbose", action="store_true")
    return p


def inspect(root: Path, limit: int) -> int:
    if not root.is_dir():
        raise FileNotFoundError(root)
    excluded = {".venv", "venv", ".git", "node_modules", "__pycache__", ".pytest_cache"}
    candidates = []
    import os
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in excluded]
        for f in files:
            if f.lower().endswith((".tif", ".tiff", ".geojson", ".gpkg")):
                path = Path(base) / f
                try:
                    size = path.stat().st_size
                except OSError:
                    continue
                candidates.append((path, size))
    print(f"Candidate raster/geometry files: {len(candidates)}")
    for path, size in candidates[:limit]:
        print(f"{size/(1024**2):8.2f} MiB  {path}")
    if len(candidates) > limit:
        print(f"... {len(candidates)-limit} omitted; use --limit to expand")
    return 0


def load_items(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out = data["features"] if isinstance(data, dict) and data.get("type") == "FeatureCollection" else data
    if not isinstance(out, list) or any(not isinstance(x, dict) for x in out):
        raise ValueError("--items-json must contain a STAC FeatureCollection or list of items")
    return out


def extract_aoi(path: Path | None) -> dict | None:
    if path is None:
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("type") == "FeatureCollection":
        if len(data["features"]) != 1:
            raise ValueError("GeoJSON FeatureCollection must contain exactly one polygon or multipolygon")
        return data["features"][0]["geometry"]
    if data.get("type") == "Feature":
        return data["geometry"]
    if data.get("type") in ("Polygon", "MultiPolygon"):
        return data
    raise ValueError("Unsupported GeoJSON structure")


def pilot(args: argparse.Namespace) -> int:
    bbox = tuple(args.bbox)
    if not (-180 <= bbox[0] < bbox[2] <= 180 and -90 <= bbox[1] < bbox[3] <= 90):
        raise ValueError("Invalid EPSG:4326 bbox")
    if not args.allow_large_aoi and (bbox[2]-bbox[0] > 0.5 or bbox[3]-bbox[1] > 0.5):
        raise ValueError("Pilot bbox exceeds 0.5 degrees; use small representative AOI")
    if not 0 <= args.cloud_max <= 100:
        raise ValueError("--cloud-max must be between 0 and 100")
    if args.max_scenes < 0:
        raise ValueError("--max-scenes must be >=0")
    start, end = utc_date(args.start), utc_date(args.end)
    issue = utc_date(args.issue_time) if args.issue_time else end
    if not start < min(end, issue):
        raise ValueError("Acquisition window must precede issue time")
    grid = Grid.load(args.template, args.grid_json).subset(bbox)
    LOG.info("Output V3-aligned subset: %s", grid.metadata())
    if args.items_json:
        items = load_items(args.items_json)
    else:
        items = stac_search(bbox, start, end, cloud_max=args.cloud_max)
    selected = filter_items(items, start, end, issue, latency_days=args.latency_days)
    selected = [i for i in selected if i.get("properties", {}).get("eo:cloud_cover", 0) is None
                or float(i.get("properties", {}).get("eo:cloud_cover", 0)) <= args.cloud_max]
    n_total = len(selected)
    truncated = args.max_scenes > 0 and n_total > args.max_scenes
    if truncated:
        selected = selected[:args.max_scenes]
    print(f"Discovered eligible Sentinel-2 scenes: {n_total}")
    print(f"Selected scenes for this run: {len(selected)}" + (" [TRUNCATED]" if truncated else ""))
    for x in selected[:20]:
        print(f"  {x['id']:<48} {x['properties']['datetime']} cloud={x['properties'].get('eo:cloud_cover','?')}")
    if args.save_items:
        args.save_items.parent.mkdir(parents=True, exist_ok=True)
        args.save_items.write_text(json.dumps({"type": "FeatureCollection", "features": items}, indent=2),
                                   encoding="utf-8")
        print(f"Saved raw STAC items: {args.save_items}")
    if args.dry_run:
        print("DRY RUN — no COG reads, no raster output; pilot not completed")
        return 0
    if not selected:
        raise RuntimeError("No source scenes for requested window/AOI; no output written")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory {args.out}")
    settings = {"bbox": list(bbox), "start_inclusive": start.isoformat(), "end_exclusive": end.isoformat(),
                "issue_time": issue.isoformat(), "latency_days": args.latency_days,
                "cloud_max_percent": args.cloud_max, "scl_clear": args.scl_clear,
                "tile_pixels": args.tile_pixels, "analysis_resolution_m": args.analysis_m,
                "query_scene_count": n_total, "processed_scene_count": len(selected),
                "truncated_scene_set": truncated, "aoi_file": str(args.aoi_geojson) if args.aoi_geojson else None}
    result = composite(grid, selected, tile_pixels=args.tile_pixels,
                       analysis_resolution_m=args.analysis_m,
                       scl_clear=tuple(args.scl_clear), aoi_geometry=extract_aoi(args.aoi_geojson))
    report = write_outputs(args.out, grid, result, selected, settings)
    report["status"] = "INCOMPLETE_SCENE_SUBSET" if truncated else "EXPLORATORY_S2_PILOT_OUTPUT"
    (args.out / "s2_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    # Update the hash of the manifest after final status assignment.
    import hashlib
    checksum_file = args.out / "checksums.sha256.json"
    hashes = json.loads(checksum_file.read_text(encoding="utf-8"))
    hashes["s2_manifest.json"] = hashlib.sha256((args.out/"s2_manifest.json").read_bytes()).hexdigest()
    checksum_file.write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(f"Wrote: {args.out}")
    print(f"Covered pixels: {report['summary']['spectrally_covered_target_pixels']} / "
          f"{report['summary']['total_target_pixels']}")
    if truncated:
        print("WARNING: partial scene set; do not promote as complete scientific pilot")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = cli_parser()
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if getattr(args, "verbose", False) else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.command == "inspect":
            return inspect(args.root, args.limit)
        if args.command == "pilot":
            return pilot(args)
        if args.command == "validate":
            from .validate import validate_export
            report = validate_export(args.out)
            print(json.dumps(report, indent=2))
            return 0 if report["ok"] else 1
        raise ValueError(f"Unknown action: {args.command}")
    except (ValueError, RuntimeError, FileNotFoundError, FileExistsError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
