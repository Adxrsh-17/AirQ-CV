"""Exact-product selection and bounded, checksum-backed native raster windows."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import rasterio
import requests
from rasterio import Affine
from rasterio.warp import transform_bounds

from .native import Raster, integer_window
from .pipeline import BANDS, utc_date
from .radiometry import Calibration, calibration, read_product_xml

SPECTRAL = dict(BANDS) | {"SCL": "scl"}
JP2_ROOT = "s3://sentinel-s2-l2a/"
PUBLIC_ORIGINAL = "https://sentinel-s2-l2a.s3.eu-central-1.amazonaws.com/"
RAW_CACHE_SCHEMA = "native_dn_crop_v1"


def sha(path):
    with path.open("rb") as f:
        return sha256_file(f)


def sha256_file(f):
    digest = sha256()
    for block in iter(lambda: f.read(1024*1024), b""):
        digest.update(block)
    return digest.hexdigest()


def atomic_json(path, data):
    temp = path.with_suffix(f".{uuid4().hex}.tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def select_items(items, start, end, issue):
    chosen, exclusions = {}, []
    for item in items:
        p = item["properties"]
        acquired = utc_date(p["datetime"])
        product = p["s2:product_uri"].removesuffix(".SAFE").split("_")
        if not start <= acquired < end:
            exclusions.append((item["id"], "outside_interval"))
            continue
        if not p.get("s2:generation_time"):
            raise ValueError(f"Unresolved source generation: {item['id']}")
        generation = utc_date(p["s2:generation_time"])
        if generation > issue:
            exclusions.append((item["id"], "post_issue_generation"))
            continue
        if (generation < acquired or len(product) != 7 or product[1] != "MSIL2A" or
                product[3] != "N" + p["s2:processing_baseline"].replace(".", "")):
            raise ValueError(f"Contradictory product identity or time: {item['id']}")
        group = tuple(product[k] for k in (0, 2, 4, 5))
        ranked = (generation, p["s2:product_uri"], item["id"])
        if group not in chosen or ranked < chosen[group][0]:
            if group in chosen:
                exclusions.append((chosen[group][1]["id"], "superseded_by_earlier_generated_version"))
            chosen[group] = (ranked, item)
        else:
            exclusions.append((item["id"], "superseded_by_earlier_generated_version"))
    return sorted((x[1] for x in chosen.values()), key=lambda item: (item["properties"]["datetime"], item["id"])), exclusions


def original_url(href):
    if not href.startswith(JP2_ROOT) or not href.endswith(".jp2"):
        raise ValueError("Unknown original JP2 asset namespace")
    return PUBLIC_ORIGINAL + href.removeprefix(JP2_ROOT)


def source_assets(item, fields, metadata_root):
    """Prefer explicit pre-04.00 COGs and exact original SAFE JP2 for newer baselines."""
    props, assets = item["properties"], item["assets"]
    safe, baseline = props["s2:product_uri"], props["s2:processing_baseline"]
    original = None
    proof = {}
    requires_original = float(baseline) >= 4 or any(
        "profile=cloud-optimized" not in assets[SPECTRAL[band]]["type"] for band in fields)
    if requires_original:
        xml = metadata_root / f"{safe}.xml"
        original = read_product_xml(xml.read_bytes(), safe, baseline)
        ref = assets.get("red-jp2", assets["red"])["href"]
        folder = original_url(ref).rsplit("/", 1)[0].removesuffix("/R10m")
        tile_info = metadata_root / f"{safe}.tile.json"
        if not tile_info.exists():
            resp = requests.get(folder+"/tileInfo.json", timeout=25)
            resp.raise_for_status()
            atomic_json(tile_info, resp.json())
        info = read_json(tile_info)
        if (str(info["productName"]).removesuffix(".SAFE") != safe.removesuffix(".SAFE") or
                utc_date(info["timestamp"]) != utc_date(props["datetime"])):
            raise ValueError("Original tileInfo does not bind the selected SAFE product and acquisition")
        proof = dict(xml_sha256=sha(xml), tile_info_sha256=sha(tile_info), tile_info_href=folder+"/tileInfo.json")
    out = {}
    for band in fields:
        asset_key = SPECTRAL[band]
        if original is not None:
            asset_key = asset_key+"-jp2" if asset_key+"-jp2" in assets else asset_key
        asset = assets[asset_key]
        if original is None and "profile=cloud-optimized" not in asset["type"]:
            raise ValueError(f"Pre-04.00 COG unavailable for {item['id']} {band}")
        href = original_url(asset["href"]) if original else asset["href"]
        decoder = Calibration(1., 0., 0, "categorical SCL") if band == "SCL" else calibration(props, band, asset, original)
        out[band] = dict(href=href, stac_key=asset_key, format="JP2" if original else "COG",
                         stac_asset=asset, decoding=asdict(decoder), original_proof=proof,
                         crs=f"EPSG:{props['proj:epsg']}")
    return out


class WindowCache:
    def __init__(self, directory, grid):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.grid = grid
        self.hits = self.opens = self.decoded_pixels = 0
        self.last_cache_receipt = None
        self.timings = dict(open_seconds=0., window_read_seconds=0., decode_seconds=0.,
                            cache_read_seconds=0., cache_write_seconds=0.)

    def native_crop(self, source):
        info = source["stac_asset"]
        transform = Affine(*info["proj:transform"][:6])
        src_shape = tuple(info["proj:shape"])
        crs = source["crs"]
        left, top = self.grid.transform @ (0, 0)
        right, bottom = self.grid.transform @ (self.grid.width, self.grid.height)
        x0, y0, x1, y1 = transform_bounds(self.grid.crs, crs, left, bottom, right, top, densify_pts=101)
        margin = 40
        window = integer_window((x0-margin, y0-margin, x1+margin, y1+margin), transform, src_shape)
        local_tr = transform @ Affine.translation(window.col_off, window.row_off)
        return transform,crs,src_shape,window,local_tr

    def read(self, source, product, band):
        transform,crs,src_shape,window,local_tr = self.native_crop(source)
        key = sha256(json.dumps([product, band, source, list(window.flatten()), RAW_CACHE_SCHEMA], sort_keys=True).encode()).hexdigest()
        path = self.directory / (key+".npz")
        receipt = path.with_suffix(".json")
        if window.width*window.height > 40_000_000 or window.width*window.height >= np.prod(src_shape)*0.5:
            raise ValueError("Requested source window exceeds the bounded native read budget")
        if path.is_file() and receipt.is_file():
            started = perf_counter()
            if read_json(receipt)["sha256"] != sha(path):
                raise ValueError(f"Corrupt native source cache: {path}")
            with np.load(path, allow_pickle=False) as a:
                data, valid = a["dn"], a["valid"]
            self.hits += 1
            self.timings["cache_read_seconds"] += perf_counter() - started
        else:
            if not window.width or not window.height:
                shape = (int(window.height), int(window.width))
                return Raster(np.empty(shape, np.float32), np.zeros(shape, bool), local_tr, crs)
            started = perf_counter()
            with rasterio.open(source["href"]) as src:
                self.timings["open_seconds"] += perf_counter() - started
                self.opens += 1
                if str(src.crs) != crs or src.transform != transform or src.shape != src_shape:
                    raise ValueError(f"Raster grid contradicts STAC: {product} {band}")
                if src.nodata is not None and src.nodata != source["decoding"]["nodata"]:
                    raise ValueError(f"Raster nodata contradicts calibration: {product} {band}")
                if (src.scales, src.offsets) != ((1.0,), (0.0,)) and (
                        not np.isclose(src.scales[0], source["decoding"]["scale"]) or
                        not np.isclose(src.offsets[0], source["decoding"]["offset"])):
                    raise ValueError(f"Raster radiometry contradicts calibration: {product} {band}")
                started = perf_counter()
                raw = src.read(1, window=window, masked=True)
                self.timings["window_read_seconds"] += perf_counter() - started
            data, valid = raw.data, ~np.ma.getmaskarray(raw)
            self.decoded_pixels += data.size
            started = perf_counter()
            temp = path.with_suffix(f".{uuid4().hex}.tmp")
            with temp.open("xb") as f:
                np.savez(f, dn=data, valid=valid)
            temp.replace(path)
            atomic_json(receipt, dict(sha256=sha(path), asset=source, product=product, band=band,
                                      native_window=list(window.flatten()), transform=list(local_tr)[:6],
                                      cache_schema=RAW_CACHE_SCHEMA))
            self.last_cache_receipt = receipt
            self.timings["cache_write_seconds"] += perf_counter() - started
        started = perf_counter()
        values, mask = Calibration(**source["decoding"]).decode(data, valid)
        self.timings["decode_seconds"] += perf_counter() - started
        return Raster(values, mask, local_tr, crs)
