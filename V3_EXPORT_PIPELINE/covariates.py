"""As-of optical and ERA5 covariates on explicitly documented spatial support."""
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from rasterio import Affine

from .contract import Grid, crop_grid, ee_time, utc, validate_remote_records
from .remote import S2_PROPERTIES, area_fraction, decode, download, finite, inventory, pack, rectangle, reduce

INDICES = dict(NDVI=("B8","B4"),NDBI=("B11","B8"),NDMI=("B8","B11"))


def windows(issue, config):
    s2_end = issue-timedelta(days=config["s2"]["latency_assumption_days"])
    s2_start = s2_end-timedelta(days=config["s2"]["lookback_days"])
    weather_end = issue-timedelta(days=config["weather"]["latency_assumption_days"])
    return (s2_start,s2_end),(weather_end-timedelta(days=1),weather_end)


def by_availability(records, issue):
    available = []
    excluded = []
    for record in records:
        # The catalogue's generation time is only a lower bound on release time.
        generation = ee_time(record["properties"].get("GENERATION_TIME"))
        seen = utc(record["timestamp_utc"])
        if generation < seen:
            raise ValueError("Optical generation timestamp precedes observation")
        (available if generation<=issue else excluded).append(record)
    return available,excluded


def optical_sources(ee, policy, grid, start, end, issue):
    if end+timedelta(days=policy["latency_assumption_days"])>issue:
        raise ValueError("Optical context contains future availability")
    collection = policy["collection"]
    limit = policy["max_sources"]
    candidates = inventory(ee,collection,rectangle(ee,grid),start,end,limit,S2_PROPERTIES)
    records = validate_remote_records(candidates,collection,start,end,limit=limit,
                                     key=lambda p:(p["system:time_start"],p["MGRS_TILE"]))
    return by_availability(records,issue)


def optical_image(ee, policy, grid, sources, region=None):
    final = ee.Projection(grid.ee_crs,list(grid.transform))
    m = policy["intermediate_cell_m"]
    interim = ee.Projection(grid.ee_crs,[m,0,0,0,-m,0])
    fields = [*policy["bands"],*INDICES]
    images = []
    for source in sources:
        raw = ee.Image(source["asset_id"])
        if region is not None:
            raw = raw.clip(region)
        scl = raw.select("SCL")
        clear = scl.remap(policy["scl_classes"],[1]*len(policy["scl_classes"]),0).eq(1)
        bands = {}
        for name in policy["bands"]:
            value = finite(raw.select(name).multiply(policy["reflectance_scale"])).updateMask(clear)
            # Sum over the intersection of source pixels with the intermediate cells.
            # Numerator and area are then summed to the 5 km grid with matching weights.
            numerator = reduce(ee,value,interim,ee.Reducer.sum())
            area = area_fraction(ee,value,interim)
            numerator = reduce(ee,numerator,final,ee.Reducer.sum())
            area = reduce(ee,area,final,ee.Reducer.sum())
            bands[name] = numerator.divide(area).updateMask(
                area.gte(policy["minimum_clear_cell_fraction"])).rename(name)
        indices = []
        for name,(a,b) in INDICES.items():
            denominator = bands[a].add(bands[b])
            result = bands[a].subtract(bands[b]).divide(denominator)
            indices.append(result.updateMask(denominator.abs().gt(1e-8)).rename(name))
        images.append(ee.Image.cat(*bands.values(),*indices))
    return pack(ee,images,fields,final),fields


def optical_request(ee, policy, grid, start, end, issue):
    sources, excluded = optical_sources(ee, policy, grid, start, end, issue)
    image, fields = optical_image(ee, policy, grid, sources)
    return image, fields, sources, excluded


def optical_footprints(ee, grid, sources):
    if not sources:
        return {}
    projection = ee.Projection(grid.ee_crs)
    images = ee.ImageCollection.fromImages([ee.Image(row["asset_id"]) for row in sources])

    def describe(obj):
        image = ee.Image(obj)
        outline = image.geometry(maxError=10).bounds(maxError=10, proj=projection)
        return ee.Dictionary({"index": image.get("system:index"), "corners": outline.coordinates()})

    footprints = {}
    for item in images.toList(len(sources)).map(describe).getInfo():
        xy = np.asarray(item["corners"][0], dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
            raise ValueError("Invalid projected optical bounds")
        footprints[item["index"]] = (*xy.min(0), *xy.max(0))
    if set(footprints) != {r["properties"]["system:index"] for r in sources}:
        raise ValueError("Incomplete optical footprint inventory")
    return footprints


def grid_tiles(grid, n):
    for row in range(0, grid.height, n):
        for col in range(0, grid.width, n):
            height, width = min(n, grid.height - row), min(n, grid.width - col)
            affine = grid.affine @ Affine.translation(col, row)
            yield (slice(row, row + height), slice(col, col + width),
                   Grid(grid.crs, tuple(affine)[:6], height, width))


def download_optical(ee, policy, grid, domain, sources, excluded):
    footprints = optical_footprints(ee, grid, sources)
    if footprints:
        lo_x, lo_y, hi_x, hi_y = grid.bounds
        if not any(w < hi_x and e > lo_x and s < hi_y and n > lo_y
                   for w, s, e, n in footprints.values()):
            raise ValueError("Optical footprints did not resolve to the target projection")

    fields = [*policy["bands"], *INDICES]

    def fetch(task):
        row, col, tile = task
        if not domain[row, col].any():
            shape = (len(fields), *tile.shape)
            data = dict(values=np.full(shape, np.nan, dtype=np.float32),
                        valid=np.zeros(shape, dtype=bool),
                        contributor_count=np.zeros(shape, dtype=np.uint16),
                        status=np.zeros(shape, dtype=np.uint8))
            return data, None
        # Pad the area of interest before dropping granules. The padding is larger
        # than both the intermediate grid cell and the footprint transform tolerance.
        left, bottom, right, top = tile.bounds
        margin = 1_000
        overlapping = []
        for source in sources:
            w, s, e, n = footprints[source["properties"]["system:index"]]
            if w < right + margin and e > left - margin and s < top + margin and n > bottom - margin:
                overlapping.append(source)
        buffered = ee.Geometry.Rectangle((left - margin, bottom - margin, right + margin, top + margin),
                                         proj=grid.ee_crs, geodesic=False)
        image, _ = optical_image(ee, policy, grid, overlapping, region=buffered)
        raw, sha = download(ee, image, fields, tile)
        data = decode(raw, fields, domain[row, col], len(overlapping), len(sources) + len(excluded))
        return data, sha

    payload, tile_receipts = {}, []
    tasks = list(grid_tiles(grid, policy.get("transport_tile_cells", 24)))
    # GDAL verifies each tile CRS and affine before we assemble the full mosaic.
    with ThreadPoolExecutor(max_workers=5) as pool:
        try:
            for index, (task, result) in enumerate(zip(tasks, pool.map(fetch, tasks)), 1):
                row, col, tile = task
                data, sha = result
                for field, values in data.items():
                    if field not in payload:
                        payload[field] = np.empty((len(fields), *grid.shape), dtype=values.dtype)
                    payload[field][:, row, col] = values
                tile_receipts.append(dict(grid=tile.metadata(), remote_tiff_sha256=sha,
                                          outside_domain=sha is None))
                if index % 6 == 0 or index == len(tasks):
                    print(f"S2 verified tiles {index}/{len(tasks)}", flush=True)
        except Exception:
            pool.shutdown(cancel_futures=True)
            raise
    return fields, payload, tile_receipts


def weather_request(ee, policy, query_grid, boundary, start, end, issue):
    lag = timedelta(days=policy["latency_assumption_days"])
    if end+lag>issue or end-start != timedelta(days=1):
        raise ValueError("Weather pilot accepts only lagged complete retrospective days")
    collection = policy["collection"]
    hour = timedelta(hours=1)
    # For an hourly accumulation, the value at the window end belongs to this day.
    end_search = end+hour
    instant = list(policy["instantaneous"])
    totals = list(policy["accumulation"])
    fields = [*instant,*totals]
    candidates = inventory(ee,collection,rectangle(ee,query_grid),start,end_search,25,())
    sources = validate_remote_records(candidates,collection,start,end_search,limit=25,
                                     key=lambda p:p["system:time_start"])
    expected = {start+i*hour for i in range(25)}
    if {utc(r["timestamp_utc"]) for r in sources} != expected:
        raise ValueError("ERA5 day has missing, duplicate or non-hourly source times")
    representative = ee.Image(sources[0]["asset_id"]).select(fields)
    info = representative.projection().getInfo()
    if info["crs"] != "EPSG:4326":
        raise ValueError("Unexpected ERA5 native grid")
    native_grid = crop_grid(info["crs"],Affine(*info["transform"]),boundary)
    projection = ee.Projection(native_grid.crs,list(native_grid.transform))
    images = []
    for record in sources:
        instant_valid = utc(record["timestamp_utc"]) < end
        accum_valid = utc(record["timestamp_utc"]) > start
        src = ee.Image(record["asset_id"]).select(fields)
        flag = ["instantaneous" for _ in instant]+["accumulation" for _ in totals]
        masks = [int(instant_valid if t=="instantaneous" else accum_valid) for t in flag]
        images.append(finite(src).updateMask(ee.Image.constant(masks).rename(fields)))
    return pack(ee,images,fields,projection,sums=totals),fields,sources,native_grid
