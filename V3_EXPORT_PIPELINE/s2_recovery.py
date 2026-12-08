"""Bounded Sentinel-2 recovery on the existing V3 optical grid."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from shutil import copyfile
from subprocess import check_output
from time import perf_counter
import warnings

import numpy as np
from rasterio import Affine

from .contract import Grid, HERE, NODATA, digest, load_boundary, read_json, target_grid, utc, write_json, z
from .covariates import INDICES, grid_tiles, optical_footprints, optical_sources, windows
from .pilot import rows, save_product
from .remote import decode, download, finite, initialize, reduce
from .verify import verify_product

PROBE_BANDS = ("B4", "B8")
MIN_DENOMINATOR = 1e-8
FIELD_GROUPS = (("B2", "B3", "B4", "B8"), ("B11", "B12"))


def subgrid(grid, row, col, height, width):
    if row < 0 or col < 0 or height <= 0 or width <= 0 or row + height > grid.height or col + width > grid.width:
        raise ValueError("Optical tile is outside the sealed grid")
    affine = grid.affine @ Affine.translation(col, row)
    return Grid(grid.crs, tuple(affine)[:6], height, width)


def source_overlaps(bounds, source_bounds, margin):
    x0, y0, x1, y1 = bounds
    w, s, e, n = source_bounds
    return w < x1 + margin and e > x0 - margin and s < y1 + margin and n > y0 - margin


def reflectance(ee, source, grid, tile, policy, bands, margin=1000):
    """Aggregate numerator and clear support together, on each native band grid."""
    x0, y0, x1, y1 = tile.bounds
    region = ee.Geometry.Rectangle((x0 - margin, y0 - margin, x1 + margin, y1 + margin),
                                   proj=grid.ee_crs, geodesic=False)
    native = ee.Image(source["asset_id"]).select([*bands, "SCL"]).clip(region)
    classes = policy["scl_classes"]
    clear = native.select("SCL").remap(classes, [1] * len(classes), 0).eq(1)
    final = ee.Projection(grid.ee_crs, list(grid.transform))
    size = policy["intermediate_cell_m"]
    interim = ee.Projection(grid.ee_crs, [size, 0, 0, 0, -size, 0])
    parts = []
    for group in FIELD_GROUPS:
        names = [b for b in group if b in bands]
        if not names:
            continue
        values = finite(native.select(names).multiply(policy["reflectance_scale"])).updateMask(clear)
        support_names = [f"{b}_area" for b in names]
        support = values.multiply(0).add(1).rename(support_names)
        summed = reduce(ee, values.addBands(support), interim, ee.Reducer.sum())
        totals = reduce(ee, summed, final, ee.Reducer.sum())
        area = totals.select(support_names).rename(names)
        average = totals.select(names).divide(area)
        parts.append(average.updateMask(area.gte(policy["minimum_clear_cell_fraction"])))
    return ee.Image.cat(*parts).select(list(bands))


def batch_image(ee, sources, grid, tile, policy, bands):
    """Return each granule's support and means, with no cross-granule EE reducers."""
    fields = [f"{band}_s{i:02d}" for i in range(len(sources)) for band in bands]
    stacks = [reflectance(ee, source, grid, tile, policy, bands)
              .rename([f"{b}_s{i:02d}" for b in bands]) for i, source in enumerate(sources)]
    values = ee.Image.cat(*stacks)
    valid = values.mask().gt(0).unmask(0, sameFootprint=False)
    return (ee.Image.cat(values.unmask(float(NODATA), sameFootprint=False),
                        valid.rename([f"{name}_count" for name in fields]),
                        valid.rename([f"{name}_valid" for name in fields])).toFloat(), fields)


def add_indices(values, bands):
    fields = dict(zip(bands, values, strict=True))
    for name, (a, b) in INDICES.items():
        if a in fields and b in fields:
            left, right = fields[a], fields[b]
            denominator = left + right
            value = np.full_like(left, np.nan)
            np.divide(left - right, denominator, out=value,
                      where=np.isfinite(denominator) & (np.abs(denominator) > MIN_DENOMINATOR))
            fields[name] = value
    return list(fields), np.stack(list(fields.values()))


def audited_settings(path):
    cfg = read_json(path)
    if cfg["project"] != "psyched-scene-453319-g3":
        raise ValueError("Recovery is restricted to the approved project")
    if cfg["issue"] not in ("2021-01-20", "2022-11-11"):
        raise ValueError("Recovery is restricted to the two planned optical dates")
    if not 1 <= cfg["tile_cells"] <= 12 or not 1 <= cfg["granules_per_request"] <= 4:
        raise ValueError("Request exceeds the recovery tile or source bound")
    return cfg


def write_npz(path, data):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **data)


def assemble_tile(granules, bands, mask, candidate_count):
    """Indices are ratios of area means per granule, then pooled over valid granules."""
    names = [*bands, *INDICES]
    shape = (len(names), *mask.shape)
    sums = np.zeros(shape, dtype=np.float64)
    counts = np.zeros(shape, dtype=np.uint16)
    for granule in granules:
        fields, result = add_indices(granule.astype(np.float64), bands)
        if fields != names:
            raise ValueError("Optical composite requires all configured bands")
        valid = np.isfinite(result) & mask
        sums += np.where(valid, result, 0)
        counts += valid
    valid = counts > 0
    values = np.full(shape, np.nan, dtype=np.float32)
    np.divide(sums, counts, where=valid, out=values)
    present = values[valid]
    if not np.isfinite(present).all() or np.any(values[:len(bands)][valid[:len(bands)]] < 0):
        raise ValueError("Unexpected nonfinite or negative Sentinel-2 SR")
    if np.any(np.abs(values[len(bands):][valid[len(bands):]]) > 1.000001):
        raise ValueError("Optical index outside the normalized range")
    np.testing.assert_array_equal(values[-1], -values[-2])
    np.testing.assert_array_equal(counts[-1], counts[-2])
    status = np.where(mask, np.where(valid, 1, 2 if candidate_count else 3), 0).astype(np.uint8)
    return names, dict(values=values, valid=valid, contributor_count=counts, status=status)


def candidate_batches(sources, footprints, tile, per_request):
    near = [s for s in sources if source_overlaps(tile.bounds,
            footprints[s["properties"]["system:index"]], margin=1000)]
    return [near[i:i+per_request] for i in range(0, len(near), per_request)]


def fetch_batches(ee, batches, grid, tile, policy, mask, run, candidate_count):
    """Submit serial requests and checksum each successful batch before the next."""
    receipts, granules = [], []
    bands = policy["bands"]
    run.mkdir()
    for i, sources in enumerate(batches):
        begin = perf_counter()
        graph, fields = batch_image(ee, sources, grid, tile, policy, bands)
        size = len(graph.serialize().encode("utf-8"))
        record = dict(batch=i, grid=tile.metadata(), fields=fields, expression_bytes=size,
                      assets=[r["asset_id"] for r in sources], bands=list(bands))
        try:
            raw, remote_hash = download(ee, graph, fields, tile)
            arrays = decode(raw, fields, mask, 1, candidate_count)
            payload = run / f"batch_{i:03d}.npz"
            write_npz(payload, arrays)
        except Exception as exc:
            record.update(status="FAILED", elapsed_seconds=perf_counter()-begin,
                          error=" ".join(str(exc).split())[:600])
            write_json(run/f"batch_{i:03d}.json",record)
            raise
        record.update(status="MEASURED", elapsed_seconds=perf_counter()-begin,
                      remote_tiff_sha256=remote_hash, arrays_sha256=digest(payload),
                      arrays_bytes=payload.stat().st_size,
                      valid_per_field=arrays["valid"].sum(axis=(1,2)).tolist())
        write_json(run/f"batch_{i:03d}.json",record)
        receipts.append(record)
        granules.extend(arrays["values"].reshape(len(sources), len(bands), *tile.shape))
        print(f"{run.name} batch {i+1}/{len(batches)} in {record['elapsed_seconds']:.1f}s",flush=True)
    fields, data = assemble_tile(granules, bands, mask, candidate_count)
    return fields, data, receipts


def inventory_plan(ee, settings, config, grid, domain, run, stage):
    issue = utc(settings["issue"] + "T00:00:00Z")
    (start, end), _ = windows(issue, config)
    policy = config["s2"]
    if stage == "benchmark":
        row, col = settings["probe_origin"]
        size = settings["tile_cells"]
        tile = subgrid(grid,row,col,size,size)
        tasks = [(slice(row,row+size),slice(col,col+size),tile)]
    else:
        tasks = list(grid_tiles(grid,settings["tile_cells"]))
    # The full grid in this lookup ensures clipping at tile boundaries cannot drop a granule.
    sources, excluded = optical_sources(ee, policy, grid, start, end, issue)
    footprints = optical_footprints(ee, grid, sources)
    batch_sets = [candidate_batches(sources,footprints,tile,settings["granules_per_request"])
                  if domain[ri,cj].any() else [] for ri,cj,tile in tasks]
    source_ids = [[ [r["asset_id"] for r in b] for b in batches] for batches in batch_sets]
    if not any(batch_sets):
        raise ValueError("No approved optical scenes overlap the requested grid")
    write_json(run/"partition_plan.json",dict(
        issue=z(issue),interval=[z(start),z(end)],grid=grid.metadata(),source_records=sources,
        excluded_by_generation_time=excluded,tiles=[dict(grid=t.metadata(),assets=ids)
        for (_,_,t),ids in zip(tasks,source_ids,strict=True)],
        in_domain_tiles=sum(bool(domain[i,j].any()) for i,j,_ in tasks),
        planned_requests=sum(map(len,batch_sets))))
    return tasks,batch_sets,sources,excluded


def partition_export(ee, settings, config, grid, domain, run, stage):
    tasks, sets, sources, excluded = inventory_plan(ee,settings,config,grid,domain,run,stage)
    plan = read_json(run/"partition_plan.json")
    if stage=="plan":
        return dict(status="PLANNED", planned_requests=plan["planned_requests"],
                    in_domain_tiles=plan["in_domain_tiles"])
    policy = config["s2"]
    fields = [*policy["bands"],*INDICES]
    visits = np.zeros(grid.shape,dtype=np.uint8)
    shape = (len(fields),*grid.shape)
    data = dict(values=np.full(shape,np.nan,np.float32),valid=np.zeros(shape,bool),
                contributor_count=np.zeros(shape,np.uint16),status=np.zeros(shape,np.uint8))
    tile_log = []
    for i, ((row,col,tile), batches) in enumerate(zip(tasks,sets,strict=True)):
        fields_hit, values, receipts = fetch_batches(ee,batches,grid,tile,policy,
            domain[row,col],run/f"tile_{i:03d}",len(sources)+len(excluded))
        if fields_hit != fields:
            raise ValueError("Optical field order mismatch")
        for key,array in values.items():
            data[key][:,row,col] = array
        visits[row,col] += 1
        tile_log.append(dict(grid=tile.metadata(), batch_records=receipts))
    if stage=="benchmark":
        row,col,tile = tasks[0]
        output = {k:v[:,row,col] for k,v in data.items()}
        expected_domain = int(domain[row,col].sum())
        path = run/"probe_arrays.npz"
        write_npz(path,output)
    else:
        np.testing.assert_array_equal(visits,1)
        output = data
        expected_domain = int(domain.sum())
        # Bind the output to the sealed recovery recipe and inventory.
        write_json(run/"plan.json",dict(recipe_sha256=digest(run/"recipe.json"),
                                       partition_sha256=digest(run/"partition_plan.json"),phase="s2_recovery"))
        row=next(r for r in rows(config) if r["kind"]=="s2" and r["issue"]==plan["issue"])
        save_product(run,row,grid,fields,{f:"1" for f in fields},output,
                     dict(source_collection=policy["collection"],source_records=sources,
                          excluded_by_generation_time=excluded, publication_time_verified=False,
                          assumed_lag_days=policy["latency_assumption_days"],recovery_tiles=tile_log))
        review_config={**config,"s2":{k:v for k,v in policy.items() if k!="transport_tile_cells"}}
        verify_product(run,row,review_config,grid,domain)
        path=run/row["directory"]/"arrays.npz"
    valid_counts=output["valid"].sum(axis=(1,2))
    if (valid_counts==0).any():
        raise ValueError("An optical field has no valid pixels in the benchmark or statewide output")
    return dict(status="MEASURED", fields=fields, n_domain=expected_domain,
                valid_per_field=valid_counts.tolist(), arrays_bytes=path.stat().st_size,
                arrays_sha256=digest(path), planned_requests=plan["planned_requests"],
                eligible_candidates=len(sources), excluded_candidates=len(excluded),
                issue=plan["issue"], interval=plan["interval"])


def probe(ee, settings, config, grid, domain, run):
    issue = utc(settings["issue"] + "T00:00:00Z")
    (start,end),_ = windows(issue, config)
    policy = config["s2"]
    row, col = settings["probe_origin"]
    size = settings["probe_cells"]
    if not 1 <= size <= 4:
        raise ValueError("The minimum probe must fit within a 4 × 4 grid")
    tile = subgrid(grid, row, col, size, size)
    mask = domain[row:row+size, col:col+size]
    if not mask.any():
        raise ValueError("Probe tile is outside Tamil Nadu")
    sources, excluded = optical_sources(ee, policy, tile, start, end, issue)
    footprints = optical_footprints(ee, tile, sources)
    (x0,y0,x1,y1) = tile.bounds
    ordered = sorted(sources, key=lambda r: r["timestamp_utc"])
    candidates = []
    for source in ordered:
        footprint = footprints[source["properties"]["system:index"]]
        if source_overlaps(tile.bounds, footprint, 0):
            w,s,e,n = footprint
            overlap = (min(x1,e) - max(x0,w)) * (min(y1,n) - max(y0,s))
            candidates.append((overlap,source))
    if not candidates:
        raise ValueError("No causal granule overlaps the probe")
    source = max(candidates, key=lambda item: item[0])[1]
    image, fields = batch_image(ee, [source], grid, tile, policy, PROBE_BANDS)
    print("probe", source["asset_id"], tile.shape, flush=True)
    expr_bytes = len(image.serialize().encode("utf-8"))
    started = perf_counter()
    raw, sha = download(ee, image, fields, tile)
    receipt_seconds = perf_counter() - started
    decoded = decode(raw, fields, mask, 1, len(sources)+len(excluded))
    names, values = add_indices(decoded["values"].astype(np.float64), PROBE_BANDS)
    if not np.isfinite(values[-1]).any():
        raise ValueError("Probe has no paired clear optical cells")
    expected = (values[1] - values[0]) / (values[1] + values[0])
    np.testing.assert_allclose(values[-1], expected, rtol=0, atol=1e-12, equal_nan=True)
    valid = np.isfinite(values)
    result = dict(values=values.astype(np.float32), valid=valid, contributor_count=valid.astype(np.uint16),
                  status=np.where(mask, np.where(valid, 1, 2), 0).astype(np.uint8))
    path = run/"probe_arrays.npz"
    write_npz(path,result)
    return dict(status="MEASURED", expression_bytes=expr_bytes, remote_seconds=receipt_seconds,
                grid=tile.metadata(), fields=names, n_domain=int(mask.sum()),
                valid_per_field=valid.sum(axis=(1,2)).tolist(),
                missing_per_field=(mask.sum()-valid.sum(axis=(1,2))).tolist(),
                value_ranges={n:[float(np.nanmin(v)),float(np.nanmax(v))] for n,v in zip(names,values)},
                source=source, interval=[start.isoformat(),end.isoformat()], issue=issue.isoformat(),
                eligible_candidates=len(sources), excluded_candidates=len(excluded),
                remote_tiff_sha256=sha, arrays_sha256=digest(path), arrays_bytes=path.stat().st_size)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage", choices=("probe","benchmark","plan","statewide"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--benchmark-receipt", type=Path)
    parser.add_argument("--first-output-receipt", type=Path)
    args=parser.parse_args()
    settings=audited_settings(args.config)
    if args.stage == "statewide":
        benchmark = read_json(args.benchmark_receipt) if args.benchmark_receipt else {}
        if benchmark.get("status")!="MEASURED" or benchmark.get("stage")!="benchmark":
            parser.error("Statewide export requires a successful full-field tile benchmark")
        if settings["issue"]=="2022-11-11":
            first = read_json(args.first_output_receipt) if args.first_output_receipt else {}
            if first.get("status")!="MEASURED" or first.get("stage")!="statewide" or first.get("issue")!="2021-01-20T00:00:00Z":
                parser.error("Verify the complete 2021-01-20 output before the second statewide export")
    config=read_json(HERE/"pilot.json")
    grid,domain=target_grid(config,load_boundary())
    run=args.output
    run.mkdir(parents=True,exist_ok=False)
    revision=check_output(["git","rev-parse","HEAD"],text=True).strip()
    snapshot = run / "source_snapshot"
    snapshot.mkdir()
    files = [*HERE.glob("*.py"), HERE/"pilot.json", HERE/"tamil_nadu.geojson"]
    for path in files:
        copyfile(path,snapshot/path.name)
    write_json(run/"recipe.json",dict(base_git_revision=revision, config=settings,
                                     source_sha256={p.name:digest(snapshot/p.name) for p in files},
                                     base_pilot_sha256=digest(HERE/"pilot.json")))
    start=perf_counter()
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        try:
            ee=initialize(settings["project"])
            ee.data.setMaxRetries(0)
            if args.stage=="probe":
                receipt=probe(ee,settings,config,grid,domain,run)
            else:
                receipt=partition_export(ee,settings,config,grid,domain,run,args.stage)
        except Exception as e:
            receipt=dict(status="FAILED",error_type=type(e).__name__,error=" ".join(str(e).split())[:600])
    receipt.update(stage=args.stage, elapsed_seconds=perf_counter()-start, recorded_at=datetime.now().astimezone().isoformat(),
                   warnings=list(dict.fromkeys(str(w.message) for w in recorded)))
    write_json(run/"attempt.json",receipt)
    print(json.dumps(receipt,indent=2),flush=True)
    return 0 if receipt["status"] in ("MEASURED","PLANNED") else 2


if __name__=="__main__":
    raise SystemExit(main())
