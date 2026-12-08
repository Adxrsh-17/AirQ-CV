"""Native-pixel footprints, per-granule means, and V3 optical compositing."""

from dataclasses import dataclass
from math import ceil, floor
from time import perf_counter

import numpy as np
from pyproj import Transformer
from rasterio import Affine
from rasterio.features import rasterize
from rasterio.warp import reproject
from rasterio.windows import Window, from_bounds
from shapely import area, box, intersection
from shapely.geometry import Polygon

NATIVE_BANDS = ("B2", "B3", "B4", "B8", "B11", "B12")
INDICES = {"NDVI": ("B8", "B4"), "NDBI": ("B11", "B8"), "NDMI": ("B8", "B11")}
FIELDS = (*NATIVE_BANDS, *INDICES)
METHOD = "native_planar_utm_pixel_intersection_v1"


@dataclass(frozen=True)
class Raster:
    data: np.ndarray
    valid: np.ndarray
    transform: Affine
    crs: str


def integer_window(bounds, transform, shape):
    w = from_bounds(*bounds, transform=transform)
    c, r = max(0, floor(w.col_off)), max(0, floor(w.row_off))
    c1, r1 = min(shape[1], ceil(w.col_off + w.width)), min(shape[0], ceil(w.row_off + w.height))
    return Window(c, r, max(0, c1-c), max(0, r1-r))


def projected_cell(grid, row, col, src_crs, subdivisions=50):
    """Densify each 5 km edge in the equal-area target CRS before reprojection."""
    t = np.arange(subdivisions) / subdivisions
    c = np.concatenate([col+t, np.full_like(t, col+1), col+1-t, np.full_like(t, col)])
    r = np.concatenate([np.full_like(t, row), row+t, np.full_like(t, row+1), row+1-t])
    x, y = grid.transform @ (c, r)
    sx, sy = Transformer.from_crs(grid.crs, src_crs, always_xy=True).transform(x, y)
    poly = Polygon(np.column_stack((sx, sy)))
    if not poly.is_valid or poly.area <= 0:
        raise ValueError("Invalid reprojected target-cell footprint")
    return poly


def pixel_weights(poly, transform, shape):
    """Interior pixels have full weight; clipped boundary pixels get exact planar weights."""
    if not (transform.a > 0 and transform.e < 0 and transform.b == transform.d == 0):
        raise ValueError("Expected north-up rectilinear native assets")
    window = integer_window(poly.bounds, transform, shape)
    w, h = int(window.width), int(window.height)
    rows = slice(int(window.row_off), int(window.row_off) + h)
    cols = slice(int(window.col_off), int(window.col_off) + w)
    if not h or not w:
        return rows, cols, np.zeros((h, w), np.float64)
    tr = transform @ Affine.translation(cols.start, rows.start)
    inside = rasterize([poly], out_shape=(h, w), transform=tr, dtype="uint8")
    on_edge = rasterize([poly.boundary], out_shape=(h, w), transform=tr, all_touched=True, dtype="uint8")
    weights = inside * abs(tr.a * tr.e) / poly.area
    rr, cc = np.where(on_edge)
    if rr.size:
        left, top = tr @ (cc, rr)
        boundary_pixels = box(left, top + tr.e, left + tr.a, top)
        weights[rr, cc] = area(intersection(boundary_pixels, poly)) / poly.area
    return rows, cols, weights


def native_scl(scl: Raster, band: Raster):
    """A 10/20 m band must share the native SCL grid origin and exact subdivisions."""
    s, b = scl.transform, band.transform
    if (scl.crs != band.crs or any(v != 0 for v in (s.b, s.d, b.b, b.d)) or
            not np.isclose(s.a/b.a, round(s.a/b.a)) or not np.isclose(s.e/b.e, round(s.e/b.e)) or
            not np.isclose((b.c-s.c)/b.a, round((b.c-s.c)/b.a)) or
            not np.isclose((b.f-s.f)/b.e, round((b.f-s.f)/b.e))):
        raise ValueError("SCL and spectral grids do not have their documented co-registration")
    code = np.zeros(band.data.shape, np.uint8)
    reproject(np.where(scl.valid, scl.data, 0).astype(np.uint8), code,
              src_transform=s, src_crs=scl.crs, dst_transform=b, dst_crs=band.crs,
              src_nodata=0, dst_nodata=0, resampling=0)
    return code


class Geometry:
    def __init__(self, grid, domain):
        self.grid = grid
        self.domain = domain
        self.polygons = {}
        self.weights = {}
        self.timings = dict(geometry_seconds=0., aggregation_seconds=0., scl_alignment_seconds=0.)

    def native_weights(self, raster):
        key = (raster.crs, raster.transform, raster.data.shape)
        if key not in self.weights:
            started = perf_counter()
            if raster.crs not in self.polygons:
                self.polygons[raster.crs] = {(r,c): projected_cell(self.grid, r, c, raster.crs)
                                            for r,c in zip(*np.where(self.domain), strict=True)}
            self.weights[key] = {idx: pixel_weights(p, raster.transform, raster.data.shape)
                                 for idx, p in self.polygons[raster.crs].items()}
            self.timings["geometry_seconds"] += perf_counter() - started
        return self.weights[key]

    def aggregate(self, raster, valid):
        field = np.full(self.domain.shape, np.nan, np.float32)
        coverage = np.zeros(self.domain.shape, np.float32)
        footprint = self.native_weights(raster)
        started = perf_counter()
        for index, (y, x, weights) in footprint.items():
            m = valid[y, x]
            fraction = weights[m].sum()
            if fraction > 1.00001:
                raise ValueError("Native pixel area exceeds the enclosing target cell")
            coverage[index] = min(1, fraction)
            if fraction > 0:
                field[index] = np.sum(raster.data[y, x][m] * weights[m]) / fraction
        self.timings["aggregation_seconds"] += perf_counter() - started
        return field, coverage


def optical_scene(geometry, scl, read_band, min_coverage, *, clear_classes=(4, 5, 6)):
    clear_scl = scl.valid & np.isin(scl.data, clear_classes)
    _, clear_area = geometry.aggregate(scl, clear_scl)
    _, observed_area = geometry.aggregate(scl, scl.valid & (scl.data > 0))
    shape = (len(FIELDS), *geometry.domain.shape)
    means = np.full(shape, np.nan, np.float32)
    coverage = np.zeros(shape, np.float32)
    if not np.any(clear_area >= min_coverage):
        return means, coverage, clear_area, observed_area
    classifications = {}
    for i, name in enumerate(NATIVE_BANDS):
        band = read_band(name)
        key = (band.data.shape, band.transform, band.crs)
        if key not in classifications:
            started = perf_counter()
            classifications[key] = np.isin(native_scl(scl, band), clear_classes)
            geometry.timings["scl_alignment_seconds"] += perf_counter() - started
        means[i], coverage[i] = geometry.aggregate(band, band.valid & classifications[key])
        means[i, coverage[i] < min_coverage] = np.nan
    for i, (one, two) in enumerate(INDICES.values(), start=len(NATIVE_BANDS)):
        a, b = NATIVE_BANDS.index(one), NATIVE_BANDS.index(two)
        den = means[a] + means[b]
        np.divide(means[a]-means[b], den, out=means[i], where=np.isfinite(den) & (np.abs(den) > 1e-8))
        coverage[i] = np.where(np.isfinite(means[i]), np.minimum(coverage[a], coverage[b]), 0)
    return means, coverage, clear_area, observed_area


def compose(granules, coverages, domain, *, candidates):
    """Equal temporal weight per accepted field/granule. Coverage averages accepted granules."""
    shape = (len(FIELDS), *domain.shape)
    if granules:
        stack = np.stack(granules)
        m = np.isfinite(stack) & domain
        n = m.sum(axis=0)
        if n.max() > 65535:
            raise ValueError("Contributor count cannot fit the V3 layout")
        count = n.astype(np.uint16)
        total = np.sum(np.where(m, stack, 0), axis=0, dtype=np.float64)
        total_area = np.sum(np.where(m, np.stack(coverages), 0), axis=0, dtype=np.float64)
    else:
        count = np.zeros(shape, np.uint16)
        total = total_area = np.zeros(shape, np.float64)
    valid = count > 0
    values = np.divide(total, count, out=np.full(shape, np.nan, np.float32), where=valid)
    area_fraction = np.divide(total_area, count, out=np.full(shape, np.nan, np.float32), where=valid)
    status = np.where(domain, np.where(valid, 1, 2 if candidates else 3), 0).astype(np.uint8)
    return dict(values=values, valid=valid, contributor_count=count, status=status), area_fraction
