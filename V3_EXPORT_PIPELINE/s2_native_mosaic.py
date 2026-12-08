"""Offline exact ownership and completeness checks for future native-optical mosaics."""

import numpy as np
from rasterio import Affine

from airq_s2_earthsearch.native import FIELDS

from .contract import digest, read_json
from .s2_native_validate import validate_tile


def check_ownership(domain, tile_size, slots):
    """Match the expected lattice, including short southern/eastern rectangles."""
    if not 1 <= tile_size <= 10:
        raise ValueError("Invalid tile size")
    h,w = domain.shape
    expected = {(r,c,min(tile_size,h-r),min(tile_size,w-c))
                for r in range(0,h,tile_size) for c in range(0,w,tile_size)
                if domain[r:r+tile_size,c:c+tile_size].any()}
    supplied = set(slots)
    if len(supplied) != len(slots) or expected != supplied:
        raise ValueError(f"Invalid mosaic ownership: {len(expected-supplied)} missing, "
                         f"{len(supplied-expected)} unexpected, {len(slots)-len(supplied)} duplicate tiles")


def verify_mosaic(pilot, directories, *, tile_size, required_issue, frozen_item_hashes):
    """Return assembled arrays only after all independent tile and mosaic checks pass."""
    plan = read_json(pilot/"plan.json")
    if digest(pilot/"domain.npy") != plan["domain_sha256"]:
        raise ValueError("V3 parent domain hash changed")
    domain = np.load(pilot/"domain.npy",allow_pickle=False)
    grid = plan["grid"]
    shape = (len(FIELDS),*domain.shape)
    result = dict(values=np.full(shape,np.nan,np.float32),valid=np.zeros(shape,bool),
                  contributor_count=np.zeros(shape,np.uint16),status=np.zeros(shape,np.uint8))
    manifest = [read_json(f/"record.json") for f in directories]
    slots = [(*x["parent_offset"],x["grid"]["height"],x["grid"]["width"]) for x in manifest]
    check_ownership(domain,tile_size,slots)
    if frozen_item_hashes != dict(zip(slots,(x["items_sha256"] for x in manifest),strict=True)):
        raise ValueError("Mosaic tile inventory differs from the frozen source plan")
    if any(x["issue"] != required_issue or x["policy"] != "rolling30" or x["cohort"] for x in manifest):
        raise ValueError("Mosaic requires one rolling30 issue without benchmark cohort restrictions")
    if len({tuple(sorted(x["pipeline_sha256"].items())) for x in manifest}) != 1:
        raise ValueError("Mosaic tiles use different processing code")
    for folder,rec,(r,c,h,w) in zip(directories,manifest,slots,strict=True):
        expected = list(Affine(*grid["transform"]) @ Affine.translation(c,r))[:6]
        if rec["grid"]["transform"] != expected:
            raise ValueError("Unexpected tile placement in mosaic")
        validate_tile(pilot,folder)
        with np.load(folder/"arrays.npz",allow_pickle=False) as arrays:
            for k in result:
                result[k][:,r:r+h,c:c+w] = arrays[k]
    if not (np.array_equal(result["valid"],np.isfinite(result["values"])) and
            np.array_equal(result["valid"],result["contributor_count"]>0) and
            np.all(result["status"][:,~domain]==0)):
        raise ValueError("Mosaic failed global support checks")
    return result
