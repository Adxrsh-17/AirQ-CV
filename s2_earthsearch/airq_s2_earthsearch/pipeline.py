"""Sentinel-2 L2A Earth Search local pilot compositor.

Reads cloud-optimized band GeoTIFFs in small projected windows. SCL and
reflectance are sampled at the same configurable metric grid; indices are
computed before spatial aggregation. This is *sampled* rather than exact
10/20-m area aggregation; that distinction is recorded in the manifest.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
import hashlib
import json
import logging
import math

import numpy as np
import rasterio
from affine import Affine
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, from_bounds, bounds as window_bounds, transform as window_transform
from rasterio.warp import transform_bounds
from shapely.geometry import box, shape, mapping
from shapely.ops import transform as shapely_transform

LOG = logging.getLogger(__name__)
API_URL = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-l2a"
# Explicit mapping avoids the historical Sentinel-2 indexing defect.
BANDS = (
    ("B2", "blue"), ("B3", "green"), ("B4", "red"),
    ("B5", "rededge1"), ("B6", "rededge2"), ("B7", "rededge3"),
    ("B8", "nir"), ("B11", "swir16"), ("B12", "swir22"),
)
OUTPUT_NAMES = tuple(x for x, _ in BANDS) + ("NDVI", "NDBI", "NDMI")
# Conservative valid SCL classes: 4 vegetation, 5 bare, 6 water.
DEFAULT_SCL_CLEAR = (4, 5, 6)
METRIC_CRS = "EPSG:32644"  # Tamil Nadu is predominantly in UTM zone 44N.


@dataclass(frozen=True)
class Grid:
    crs: str
    transform: Affine
    width: int
    height: int

    @classmethod
    def load(cls, template: Path | None = None, grid_json: Path | None = None) -> "Grid":
        if (template is None) == (grid_json is None):
            raise ValueError("Specify exactly one of --template and --grid-json")
        if template is not None:
            with rasterio.open(template) as ds:
                if ds.crs is None:
                    raise ValueError("Template raster has no CRS")
                return cls(str(ds.crs), ds.transform, ds.width, ds.height)
        d = json.loads(grid_json.read_text(encoding="utf-8"))
        if "transform" in d:
            aff = Affine(*d["transform"][:6])
        elif "bounds" in d:
            from rasterio.transform import from_bounds as affine_bounds
            aff = affine_bounds(*d["bounds"], int(d["width"]), int(d["height"]))
        else:
            raise ValueError("Grid JSON requires transform or bounds")
        if not d.get("crs") or int(d["width"]) < 1 or int(d["height"]) < 1:
            raise ValueError("Invalid CRS/shape in grid JSON")
        return cls(str(d["crs"]), aff, int(d["width"]), int(d["height"]))

    def subset(self, bbox: tuple[float, float, float, float] | None) -> "Grid":
        if bbox is None:
            return self
        if not (bbox[0] < bbox[2] and bbox[1] < bbox[3]):
            raise ValueError("Invalid geographic bbox")
        rect = transform_bounds("EPSG:4326", self.crs, *bbox, densify_pts=21)
        w = from_bounds(*rect, transform=self.transform)
        left = max(0, math.floor(w.col_off))
        top = max(0, math.floor(w.row_off))
        right = min(self.width, math.ceil(w.col_off + w.width))
        bottom = min(self.height, math.ceil(w.row_off + w.height))
        if left >= right or top >= bottom:
            raise ValueError("Geographic bbox does not intersect template grid")
        win = Window(left, top, right-left, bottom-top)
        return Grid(self.crs, window_transform(win, self.transform), int(win.width), int(win.height))

    def metadata(self) -> dict:
        return {"crs": self.crs, "transform": list(self.transform)[:6],
                "width": self.width, "height": self.height}


def utc_date(value: str) -> datetime:
    out = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return out.replace(tzinfo=timezone.utc) if out.tzinfo is None else out.astimezone(timezone.utc)


def filter_items(items: list[dict], start: datetime, end: datetime,
                 issue_time: datetime, latency_days: float = 0.0) -> list[dict]:
    if end <= start or latency_days < 0:
        raise ValueError("Bad date range/latency")
    cutoff = min(end, issue_time - timedelta(days=latency_days))
    kept = []
    for item in items:
        acquired = utc_date(item["properties"]["datetime"])
        # End-exclusive: avoid observations unavailable when forecast is issued.
        if start <= acquired < cutoff:
            kept.append(item)
    return sorted(kept, key=lambda i: (i["properties"]["datetime"], i["id"]))


def stac_search(bbox: tuple[float, float, float, float], start: datetime, end: datetime,
                *, cloud_max: float = 100.0, max_search_items: int = 2000) -> list[dict]:
    """Server STAC search; cap causes an explicit error rather than silent truncation."""
    import requests
    from urllib.parse import urljoin
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    session = requests.Session()
    retry = Retry(total=4, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=frozenset(("GET", "POST")))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    base_body: dict = {"collections": [COLLECTION], "bbox": list(bbox),
                        "datetime": f"{start.isoformat().replace('+00:00','Z')}/{end.isoformat().replace('+00:00','Z')}",
                        "limit": 100}
    url = API_URL + "/search"
    method = "POST"
    body: dict | None = base_body
    out: dict[str, dict] = {}
    n_pages = 0
    while url:
        n_pages += 1
        if n_pages > 50:
            raise RuntimeError("Unexpected STAC pagination (>50 pages)")
        response = (session.post(url, json=body, timeout=90) if method == "POST"
                    else session.get(url, timeout=90))
        response.raise_for_status()
        payload = response.json()
        for item in payload.get("features", []):
            if item.get("collection") not in (None, COLLECTION):
                continue
            cloud = item.get("properties", {}).get("eo:cloud_cover")
            if cloud is not None and float(cloud) > cloud_max:
                continue
            out[item["id"]] = item
            if len(out) > max_search_items:
                raise RuntimeError(f"STAC query returned more than {max_search_items} scenes; narrow the AOI/date")
        next_page = next((l for l in payload.get("links", []) if l.get("rel") == "next"), None)
        if not next_page:
            break
        url = urljoin(url, next_page["href"])
        method = next_page.get("method", "GET").upper()
        body = next_page.get("body", base_body if method == "POST" else None)
        if method not in ("GET", "POST"):
            raise RuntimeError(f"Unsupported STAC pagination method {method}")
    return list(out.values())


def read_raster(asset: dict[str, Any], transform: Affine, width: int, height: int,
                *, categorical: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
    """Read raster COG via range requests; do not let GDAL silently scale raw DNs."""
    href = asset.get("href")
    if not href:
        raise ValueError("STAC asset lacks href")
    # No unbounded full-image read; WarpedVRT limits reads to the analysis window.
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                      GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="1",
                      CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF"):
        with rasterio.open(href) as src:
            if src.crs is None:
                raise ValueError(f"Raster asset has no CRS: {href}")
            with WarpedVRT(src, crs=METRIC_CRS, transform=transform,
                           width=width, height=height,
                           resampling=Resampling.nearest,
                           nodata=src.nodata) as vrt:
                raw = vrt.read(1, masked=True)
            valid = ~np.ma.getmaskarray(raw)
            arr = np.asarray(raw.data)
            if categorical:
                return arr.astype(np.int16), valid, {"href": href}
            meta = (asset.get("raster:bands") or [{}])[0]
            # Earth Search specifically documents scale/offset in STAC raster:bands.
            if meta.get("scale") is None:
                raise ValueError(f"Asset missing raster:bands scale; cannot infer reflectance safely: {href}")
            scale, offset = float(meta["scale"]), float(meta.get("offset", 0.0))
            if not math.isfinite(scale) or not math.isfinite(offset) or scale <= 0:
                raise ValueError(f"Invalid radiometry scale/offset for {href}")
            reflectance = arr.astype(np.float32) * scale + offset
            valid &= np.isfinite(reflectance)
            return reflectance, valid, {"href": href, "scale": scale, "offset": offset,
                                         "offset_explicit": "offset" in meta}


def analysis_mapping(grid: Grid, win: Window, resolution_m: int,
                     *, aoi_geometry: dict | None = None) -> tuple[Affine, int, int, np.ndarray,
                                                                np.ndarray, np.ndarray]:
    if not 20 <= resolution_m <= 1000:
        raise ValueError("Analysis resolution must be 20..1000 metres")
    wb = window_bounds(win, grid.transform)
    rect = transform_bounds(grid.crs, METRIC_CRS, *wb, densify_pts=21)
    x0, y0, x1, y1 = rect
    width = max(1, math.ceil((x1-x0) / resolution_m))
    height = max(1, math.ceil((y1-y0) / resolution_m))
    if width * height > 1_500_000:
        raise ValueError("Intermediate analysis tile too large; reduce --tile-pixels or raise --analysis-m")
    fine_tr = Affine.translation(x0, y1) * Affine.scale(resolution_m, -resolution_m)
    x = x0 + (np.arange(width) + 0.5) * resolution_m
    y = y1 - (np.arange(height) + 0.5) * resolution_m
    xx, yy = np.meshgrid(x, y)
    if grid.crs == METRIC_CRS:
        xs, ys = xx, yy
    else:
        xs, ys = Transformer.from_crs(METRIC_CRS, grid.crs, always_xy=True).transform(xx, yy)
    inv = ~window_transform(win, grid.transform)
    cols, rows = inv * (xs, ys)
    cols = np.floor(cols).astype(np.int32)
    rows = np.floor(rows).astype(np.int32)
    inside = (cols >= 0) & (cols < int(win.width)) & (rows >= 0) & (rows < int(win.height))
    if aoi_geometry is not None:
        geom = shapely_transform(Transformer.from_crs("EPSG:4326", METRIC_CRS,
                                                     always_xy=True).transform,
                                 shape(aoi_geometry))
        inside &= geometry_mask([mapping(geom)], out_shape=(height, width),
                                transform=fine_tr, invert=True)
    indices = rows * int(win.width) + cols
    return fine_tr, width, height, indices, inside, np.asarray(inside).reshape(-1)


def norm_index(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    denom = x + y
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(np.abs(denom) > 1e-4, (x-y)/denom, np.nan)
    return np.where(np.isfinite(ratio) & (np.abs(ratio) <= 1), ratio, np.nan).astype(np.float32)


def scene_intersects(item: dict, grid: Grid, win: Window) -> bool:
    if not item.get("geometry"):
        return True
    b = transform_bounds(grid.crs, "EPSG:4326", *window_bounds(win, grid.transform), densify_pts=21)
    return bool(shape(item["geometry"]).intersects(box(*b)))


def composite(grid: Grid, items: list[dict], *, tile_pixels: int = 4,
              analysis_resolution_m: int = 60,
              scl_clear: tuple[int, ...] = DEFAULT_SCL_CLEAR,
              aoi_geometry: dict | None = None,
              read_fn=read_raster) -> dict[str, np.ndarray]:
    if not (1 <= tile_pixels <= 32):
        raise ValueError("tile_pixels must be 1..32")
    if not scl_clear or any(c not in (4, 5, 6, 7) for c in scl_clear):
        raise ValueError("Only explicit SCL clear classes 4,5,6,7 may be requested")
    sums = np.zeros((len(OUTPUT_NAMES), grid.height, grid.width), np.float64)
    counts = np.zeros_like(sums, dtype=np.uint32)
    scene_count = np.zeros((grid.height, grid.width), np.uint16)
    clear_count = np.zeros((grid.height, grid.width), np.uint32)
    covered_count = np.zeros((grid.height, grid.width), np.uint32)

    for r0 in range(0, grid.height, tile_pixels):
        for c0 in range(0, grid.width, tile_pixels):
            win = Window(c0, r0, min(tile_pixels, grid.width-c0),
                         min(tile_pixels, grid.height-r0))
            tile_h, tile_w = int(win.height), int(win.width)
            tr, fw, fh, idx, inside, _ = analysis_mapping(
                grid, win, analysis_resolution_m, aoi_geometry=aoi_geometry)
            index = idx.ravel()
            interior = inside.ravel()
            n = tile_w*tile_h
            tile_sum = np.zeros((len(OUTPUT_NAMES), n), np.float64)
            tile_cnt = np.zeros((len(OUTPUT_NAMES), n), np.uint32)
            tile_scene = np.zeros(n, np.uint32)
            tile_clear = np.zeros(n, np.uint32)
            tile_covered = np.zeros(n, np.uint32)
            subset = [i for i in items if scene_intersects(i, grid, win)]
            LOG.info("Processing coarse tile row=%d col=%d, %d scenes", r0, c0, len(subset))
            for item in subset:
                assets = item["assets"]
                missing = [name for _, name in BANDS if name not in assets]
                if "scl" not in assets or missing:
                    raise RuntimeError(f"STAC item {item['id']} lacks required assets: scl, {missing}")
                scl, scl_mask, _ = read_fn(assets["scl"], tr, fw, fh, categorical=True)
                support = inside & scl_mask & (scl > 0)
                cloud_good = support & np.isin(scl, scl_clear)
                if support.any():
                    tile_covered += np.bincount(index[support.ravel()], minlength=n).astype(np.uint32)
                if cloud_good.any():
                    tile_clear += np.bincount(index[cloud_good.ravel()], minlength=n).astype(np.uint32)
                if not cloud_good.any():
                    continue
                refl = []
                all_valid = cloud_good.copy()
                for _, asset_name in BANDS:
                    band, good, _ = read_fn(assets[asset_name], tr, fw, fh)
                    refl.append(band)
                    all_valid &= good
                if not all_valid.any():
                    continue
                # Scene contributed only if a common valid spectral sample exists.
                good_index = index[all_valid.ravel()]
                present = np.bincount(good_index, minlength=n) > 0
                tile_scene += present.astype(np.uint32)
                derived = (norm_index(refl[6], refl[2]),    # NDVI: B8,B4
                           norm_index(refl[7], refl[6]),    # NDBI: B11,B8
                           norm_index(refl[6], refl[7]))   # NDMI: B8,B11
                for b, array in enumerate([*refl, *derived]):
                    valid = all_valid & np.isfinite(array)
                    indices = index[valid.ravel()]
                    if len(indices) == 0:
                        continue
                    tile_cnt[b] += np.bincount(indices, minlength=n).astype(np.uint32)
                    tile_sum[b] += np.bincount(indices, weights=array[valid].ravel(),
                                               minlength=n)
            rr = slice(r0, r0+tile_h)
            cc = slice(c0, c0+tile_w)
            sums[:, rr, cc] = tile_sum.reshape(-1, tile_h, tile_w)
            counts[:, rr, cc] = tile_cnt.reshape(-1, tile_h, tile_w)
            scene_count[rr, cc] = np.minimum(tile_scene.reshape(tile_h, tile_w), 65535).astype(np.uint16)
            clear_count[rr, cc] = tile_clear.reshape(tile_h, tile_w)
            covered_count[rr, cc] = tile_covered.reshape(tile_h, tile_w)
    values = np.full(sums.shape, np.nan, np.float32)
    np.divide(sums, counts, out=values, where=(counts > 0))
    fraction = np.full(covered_count.shape, np.nan, np.float32)
    np.divide(clear_count, covered_count, out=fraction, where=covered_count > 0)
    return {"values": values, "valid_samples": counts, "scene_count": scene_count,
            "clear_fraction": fraction, "clear_samples": clear_count,
            "covered_samples": covered_count}


def write_outputs(out: Path, grid: Grid, result: dict, items: list[dict],
                  settings: dict) -> dict:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory already has files: {out}; choose a fresh --out")
    out.mkdir(parents=True, exist_ok=True)
    profile = dict(driver="GTiff", height=grid.height, width=grid.width, count=1,
                   crs=grid.crs, transform=grid.transform, compress="DEFLATE", tiled=False)
    paths = {}
    for key in ("values", "valid_samples", "scene_count", "clear_fraction",
                "clear_samples", "covered_samples"):
        arr = result[key]
        dtype = arr.dtype
        count = arr.shape[0] if arr.ndim == 3 else 1
        p = out / ("s2_"+key+".tif")
        opts = {**profile, "dtype": str(dtype), "count": count,
                "nodata": np.nan if np.issubdtype(dtype, np.floating) else None}
        with rasterio.open(p, "w", **opts) as ds:
            if arr.ndim == 2:
                ds.write(arr, 1)
            else:
                ds.write(arr)
                if count == len(OUTPUT_NAMES):
                    ds.descriptions = OUTPUT_NAMES
        paths[key] = p.name
    any_valid = result["valid_samples"][:9].min(axis=0) > 0
    doc = {
        "status": "EXPLORATORY_S2_PILOT_OUTPUT",
        "provider": "Element84 Earth Search", "stac_api": API_URL,
        "collection": COLLECTION, "band_names": list(OUTPUT_NAMES),
        "grid": grid.metadata(), "settings": settings,
        "quality_classes": {"SCL_allowed": list(settings["scl_clear"]),
                            "SCL_zero": "source nodata; excluded"},
        "aggregation": "nearest reflectance and SCL at configurable metric sampling grid; "
                       "indices computed per sample before arithmetic means; "
                       "NOT exact native 10/20m area average",
        "source_items": [{"id": item["id"], "datetime": item["properties"]["datetime"],
                          "eo:cloud_cover": item["properties"].get("eo:cloud_cover"),
                          "collection": item.get("collection", COLLECTION),
                          "assets": {name: {"href": item["assets"][name].get("href"),
                                                "raster:bands": item["assets"][name].get("raster:bands")}
                                     for name in ["scl", *(key for _, key in BANDS)]}
                          } for item in items],
        "outputs": paths,
        "summary": {"spectrally_covered_target_pixels": int(any_valid.sum()),
                    "total_target_pixels": int(any_valid.size),
                    "coverage_percent": float(100*any_valid.mean()),
                    "observed_scene_count_max": int(result["scene_count"].max()),
                    "missing_data_not_filled": True},
        "limitations": ["Reflectance is spatially sampled at analysis_resolution_m, not a native-resolution area mean.",
                        "Scene-level cloud filter and SCL validity policy may differ from Earth Engine workflow.",
                        "Acquisition timestamp is available; exact user-time product publication latency is not proven.",
                        "No claim of equivalence to the existing V3 optical contract without validation."],
    }
    manifest = out / "s2_manifest.json"
    manifest.write_text(json.dumps(doc, indent=2, allow_nan=False), encoding="utf-8")
    hashes = {}
    for p in [*paths.values(), manifest.name]:
        h = hashlib.sha256()
        with (out/p).open("rb") as f:
            for chunk in iter(lambda: f.read(1024*1024), b""):
                h.update(chunk)
        hashes[p] = h.hexdigest()
    (out / "checksums.sha256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    return doc
