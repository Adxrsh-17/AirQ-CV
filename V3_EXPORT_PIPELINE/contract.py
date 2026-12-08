"""Grid, date, and lineage contracts for the bounded pilot."""
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
import hashlib
import json
from math import ceil, floor
from pathlib import Path
import re

import numpy as np
from rasterio import Affine
from rasterio.features import bounds, geometry_mask
from rasterio.warp import transform_geom
from rasterio.crs import CRS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRODUCTS = ("NO2", "CO", "SO2")
EXPECTED_L3 = dict(NO2="tropospheric_NO2_column_number_density",
                   CO="CO_column_number_density", SO2="SO2_column_number_density")
SAFE_CUTOFF = date(2023, 1, 1)
# Use an exact sentinel within Earth Engine's scalar/integer encoding range.
# It is verified against the independently exported mask, then replaced by NaN.
NODATA = np.float32(-16_777_216)
OFF_DOMAIN, VALID, UNATTRIBUTED_GAP, NO_CATALOG_ASSET = range(4)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    with Path(path).open("x", encoding="utf-8") as out:
        json.dump(payload, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")


def utc(value):
    result = datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise ValueError("Expected timezone-aware UTC datetime")
    return result.astimezone(UTC)


def z(value):
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def midnight(value):
    return datetime.combine(value, datetime.min.time(), tzinfo=UTC)


def ee_time(ms):
    if not isinstance(ms, (int, float)) or isinstance(ms, bool):
        raise ValueError("Missing or nonnumeric source timestamp")
    return datetime.fromtimestamp(ms / 1000.0, tz=UTC)


@dataclass(frozen=True)
class Grid:
    crs: str
    transform: tuple
    height: int
    width: int

    @property
    def affine(self):
        return Affine(*self.transform)

    @property
    def shape(self):
        return self.height, self.width

    @property
    def bounds(self):
        lower = self.affine @ (0, self.height)
        upper = self.affine @ (self.width, 0)
        return (*lower, *upper)

    def metadata(self):
        return dict(crs=self.crs, transform=list(self.transform),
                    height=self.height, width=self.width)

    @property
    def ee_crs(self):
        # The backend accepts the equivalent WKT for EPSG:6933, but rejects its code.
        return CRS.from_epsg(6933).to_wkt() if self.crs == "EPSG:6933" else self.crs

    def ee_grid(self):
        keys = ("scaleX", "shearX", "translateX", "shearY", "scaleY", "translateY")
        crs_key = "crsCode" if self.ee_crs == self.crs else "crsWkt"
        return {crs_key: self.ee_crs, "affineTransform": dict(zip(keys, self.transform)),
                "dimensions": dict(width=self.width, height=self.height)}


def crop_grid(crs, affine, geom):
    if not (affine.a > 0 and affine.e < 0 and affine.b == affine.d == 0):
        raise ValueError("Expected a rectilinear, north-up source grid")
    lo_x,lo_y,hi_x,hi_y = bounds(geom)
    col0,row0 = (~affine) @ (lo_x,hi_y)
    col1,row1 = (~affine) @ (hi_x,lo_y)
    col,row = floor(col0),floor(row0)
    return Grid(crs, tuple(affine @ Affine.translation(col,row))[:6],
                ceil(row1)-row, ceil(col1)-col)


def load_boundary(path=HERE / "tamil_nadu.geojson"):
    doc = read_json(path)
    features = doc["features"]
    if len(features) != 1 or features[0]["properties"].get("shapeISO") != "IN-TN":
        raise ValueError("Boundary must contain only the documented IN-TN feature")
    geom = features[0]["geometry"]
    if geom["type"] not in ("Polygon", "MultiPolygon"):
        raise ValueError("Expected a polygonal boundary")
    return geom


def target_grid(config, boundary):
    crs = config["target_crs"]
    cell = config["target_cell_m"]
    region = transform_geom("EPSG:4326", crs, boundary)
    grid = crop_grid(crs, Affine.scale(cell,-cell), region)
    domain = geometry_mask([region],out_shape=grid.shape,transform=grid.affine,
                           all_touched=False,invert=True)
    if not domain.any():
        raise ValueError("Boundary does not intersect proposed output grid")
    return grid,domain


def validate_config(config):
    if set(config["s5p"]) != set(PRODUCTS):
        raise ValueError("Exactly the three declared products are required")
    for name,band in EXPECTED_L3.items():
        product = config["s5p"][name]
        if (product["collection"],product["band"],product["units"]) != (
                f"COPERNICUS/S5P/OFFL/L3_{name}",band,"mol m-2"):
            raise ValueError(f"Unreviewed gas source, band or units for {name}")
    if config["s2"]["collection"] != "COPERNICUS/S2_SR_HARMONIZED" or config["weather"]["collection"] != "ECMWF/ERA5/HOURLY":
        raise ValueError("Unreviewed covariate collection")
    if set(config["s2"]["scl_classes"]) != {4,5,6} or config["s2"]["reflectance_scale"] != .0001:
        raise ValueError("Unreviewed optical validity or scale")
    if config["cadence_days"] != 5 or config["target_cell_m"] != 5000:
        raise ValueError("Unreviewed grid or cadence")
    if CRS.from_string(config["target_crs"]) != CRS.from_epsg(6933):
        raise ValueError("Expected the declared equal-area V3 grid")
    if not 0 < config["minimum_orbit_coverage"] <= 1:
        raise ValueError("Invalid minimum cell coverage")
    if config["s2"]["latency_assumption_days"] < 0 or config["weather"]["latency_assumption_days"] < 0:
        raise ValueError("Future covariates are forbidden")
    historical = date.fromisoformat(config["historical_start_utc"])
    historical_end = date.fromisoformat(config["historical_end_exclusive_utc"])
    cutoff = date.fromisoformat(config["pilot_cutoff_exclusive_utc"])
    if cutoff > SAFE_CUTOFF or cutoff > historical_end:
        raise ValueError("Pilot cutoff exceeds the pre-2023 authorization")
    starts = [date.fromisoformat(d) for d in config["pilot_starts_utc"]]
    step = timedelta(days=config["cadence_days"])
    if not 1 <= len(starts) <= 8 or starts != sorted(set(starts)):
        raise ValueError("Pilot requires a bounded, unique, sorted window list")
    for day in starts:
        if day < historical or day+step > cutoff or (day-historical)%step:
            raise ValueError(f"Invalid, protected or misaligned window {day}")
    selected = config["covariate_window_starts_utc"]
    if len(selected)>2 or not set(selected) <= set(config["pilot_starts_utc"]):
        raise ValueError("Unbounded or off-schedule covariate windows")
    return [(midnight(day),midnight(day+step)) for day in starts]


def validate_remote_records(records, collection, start, end, *, limit, key, time_rule="start"):
    if len(records)>limit:
        raise ValueError(f"Bounded source inventory exceeded for {collection}")
    normalized = []
    ids = set()
    groups = set()
    for original in records:
        properties = original["properties"]
        index = properties.get("system:index")
        if not isinstance(index,str) or not re.fullmatch(r"[A-Za-z0-9_.-]+",index):
            raise ValueError("Missing or unexpected source index")
        asset = f"{collection}/{index}"
        timestamp = ee_time(properties.get("system:time_start"))
        if not start <= timestamp < end:
            raise ValueError(f"Source timestamp escaped interval for {asset}")
        if time_rule == "whole_orbit":
            # For 2019–24 OFFL product IDs also identify the complete sensing interval.
            product_id = properties.get("PRODUCT_ID") or ""
            match = re.match(r"S5P_OFFL_L2__.*?_(\d{8}T\d{6})_(\d{8}T\d{6})_",product_id)
            if match is None:
                raise ValueError(f"Cannot recover OFFL sensing interval from {asset}")
            sensing_start,sensing_end = (datetime.strptime(t,"%Y%m%dT%H%M%S").replace(tzinfo=UTC)
                                         for t in match.groups())
            if not (start <= sensing_start < sensing_end <= end):
                # Do not assign an orbit that straddles a window boundary to either window.
                continue
        group = key(properties)
        if group is None or group in groups or asset in ids:
            raise ValueError(f"Missing or duplicate observation group for {asset}")
        ids.add(asset)
        groups.add(group)
        record = dict(asset_id=asset, timestamp_utc=z(timestamp), properties=properties)
        if time_rule == "whole_orbit":
            record.update(sensing_start_utc=z(sensing_start),sensing_end_utc=z(sensing_end))
        normalized.append(record)
    return normalized
