"""Persistent index of completed native DN windows, independent of forecast issues."""

from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np
from rasterio import Affine

from .assets import RAW_CACHE_SCHEMA, WindowCache, read_json, sha
from .native import Raster
from .pipeline import utc_date
from .radiometry import Calibration


def identity(product, band, source):
    payload = [RAW_CACHE_SCHEMA,product, band, {k: v for k, v in source.items() if k != "range_probes"}]
    return sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest()


class SourceIndex:
    def __init__(self, path):
        path.parent.mkdir(parents=True,exist_ok=True)
        self.db = sqlite3.connect(path,timeout=30)
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS acquisitions (
                product TEXT PRIMARY KEY, acquired TEXT NOT NULL, generated TEXT NOT NULL,
                baseline TEXT NOT NULL, item TEXT NOT NULL, coverage TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS windows (
                fingerprint TEXT NOT NULL, file TEXT NOT NULL,
                c INTEGER NOT NULL, r INTEGER NOT NULL, w INTEGER NOT NULL, h INTEGER NOT NULL,
                sha256 TEXT NOT NULL, source TEXT NOT NULL, product TEXT NOT NULL, band TEXT NOT NULL,
                PRIMARY KEY(fingerprint,file)
            );
            CREATE INDEX IF NOT EXISTS crop_lookup ON windows(fingerprint,c,r,w,h);
        """)

    def acquisition(self, item):
        p = item["properties"]
        product = p["s2:product_uri"]
        values = (product,utc_date(p["datetime"]).isoformat(),utc_date(p["s2:generation_time"]).isoformat(),
                  p["s2:processing_baseline"],item["id"],json.dumps(item.get("bbox",[])))
        previous = self.db.execute("SELECT * FROM acquisitions WHERE product=?",(product,)).fetchone()
        if previous and previous[:4] != values[:4]:
            raise ValueError("Conflicting acquisition metadata for the same SAFE product")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO acquisitions VALUES (?,?,?,?,?,?)",values)

    def index_cache(self, directory):
        """Register receipts. Verify content before every use, including newly imported files."""
        return self.index_receipts(directory.glob("*.json"))

    def index_receipts(self, paths):
        rows = []
        for path in paths:
            raw = path.with_suffix(".npz")
            if not raw.is_file():
                continue
            rec = read_json(path)
            if not {"product","asset","band","native_window","sha256","transform"} <= rec.keys():
                continue
            if "cache_schema" not in rec:
                legacy_identity = [rec[k] for k in ("product","band","asset","native_window")] + [RAW_CACHE_SCHEMA]
                if sha256(json.dumps(legacy_identity,sort_keys=True).encode()).hexdigest()!=path.stem:
                    raise ValueError(f"Unrecognized legacy raw-window identity: {path}")
            elif rec["cache_schema"] != RAW_CACHE_SCHEMA:
                raise ValueError(f"Unrecognized raw-window schema: {path}")
            c,r,w,h = rec["native_window"]
            proj = rec["asset"]["stac_asset"]
            height,width = proj["proj:shape"]
            expected = Affine(*proj["proj:transform"][:6]) @ Affine.translation(c,r)
            if (not all(v == int(v) for v in (c,r,w,h)) or not (0<=c<c+w<=width and 0<=r<r+h<=height)
                    or list(expected)[:6] != rec["transform"]):
                raise ValueError(f"Invalid indexed native source crop: {path}")
            token = identity(rec["product"],rec["band"],rec["asset"])
            rows.append((token,str(raw.resolve()),int(c),int(r),int(w),int(h),rec["sha256"],
                         json.dumps(rec["asset"],sort_keys=True),rec["product"],rec["band"]))
        with self.db:
            self.db.executemany("INSERT OR IGNORE INTO windows VALUES (?,?,?,?,?,?,?,?,?,?)",rows)
        return len(rows)

    def find(self, product, band, source, crop):
        c,r,w,h = crop
        token = identity(product,band,source)
        return self.db.execute("""SELECT file,c,r,w,h,sha256 FROM windows WHERE fingerprint=?
            AND c<=? AND r<=? AND c+w>=? AND r+h>=? ORDER BY w*h ASC,file ASC LIMIT 1""",
            (token,c,r,c+w,r+h)).fetchone()


class IndexedWindowCache(WindowCache):
    def __init__(self, directory, grid, index, *, cache_only=False):
        super().__init__(directory,grid)
        self.index = index
        self.cache_only = cache_only
        self.covering_hits = 0

    def read(self, source, product, band):
        _,crs,_,crop,tr = self.native_crop(source)
        covered = self.index.find(product,band,source,crop.flatten()) if crop.width and crop.height else None
        if covered:
            t = perf_counter()
            file,c,r,w,h,digest = covered
            path = Path(file)
            if not path.is_file() or sha(path)!=digest:
                raise ValueError(f"Indexed window is missing or failed checksum: {path}")
            with np.load(path,allow_pickle=False) as cache:
                data,valid = cache["dn"],cache["valid"]
                if data.shape!=(h,w) or valid.shape!=data.shape or valid.dtype!=np.bool_:
                    raise ValueError("Indexed source window has invalid geometry or mask")
                c0,r0 = int(crop.col_off-c),int(crop.row_off-r)
                w0,h0 = int(crop.width),int(crop.height)
                data,valid = data[r0:r0+h0,c0:c0+w0],valid[r0:r0+h0,c0:c0+w0]
            self.timings["cache_read_seconds"] += perf_counter()-t
            t = perf_counter()
            value,mask = Calibration(**source["decoding"]).decode(data,valid)
            self.timings["decode_seconds"] += perf_counter()-t
            self.hits += 1
            self.covering_hits += int(w0!=w or h0!=h)
            return Raster(value,mask,tr,crs)
        if self.cache_only and crop.width and crop.height:
            raise FileNotFoundError(f"No sealed native window for {product}/{band}, crop={crop.flatten()}")
        n = self.opens
        raster = super().read(source,product,band)
        if self.opens>n:
            self.index.index_receipts([self.last_cache_receipt])
        return raster
