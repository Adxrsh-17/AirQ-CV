"""Select verified decoding rules for original Sentinel-2 DNs and Earth Search assets."""

from dataclasses import dataclass
from math import isclose, isfinite
from xml.etree import ElementTree

import numpy as np


ESA_BANDS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12")


class UnresolvedRadiometry(ValueError):
    pass


@dataclass(frozen=True)
class Calibration:
    scale: float
    offset: float
    nodata: int
    evidence: str
    saturated: int | None = None

    def decode(self, raw, raster_valid):
        valid = raster_valid & (raw != self.nodata) & np.isfinite(raw)
        if self.saturated is not None:
            valid &= raw != self.saturated
        # Move the offset into DN space so the exact corrected zero does not
        # acquire a spurious sign from two rounded reflectance operations.
        reflectance = (raw.astype(np.float32) + self.offset/self.scale) * self.scale
        return reflectance, valid & np.isfinite(reflectance)


def read_product_xml(data, safe, baseline):
    doc = ElementTree.fromstring(data)
    for el in doc.iter():
        el.tag = el.tag.rsplit("}", 1)[-1]
    if doc.findtext(".//PRODUCT_URI") != safe or doc.findtext(".//PROCESSING_BASELINE") != baseline:
        raise UnresolvedRadiometry("Original XML identity or processing baseline differs from STAC")
    quant = float(doc.findtext(".//BOA_QUANTIFICATION_VALUE"))
    special = {x.findtext("SPECIAL_VALUE_TEXT"): int(x.findtext("SPECIAL_VALUE_INDEX"))
               for x in doc.findall(".//Special_Values")}
    offsets = {ESA_BANDS[int(x.attrib["band_id"])]: float(x.text) for x in doc.findall(".//BOA_ADD_OFFSET")}
    if (not isfinite(quant) or quant <= 0 or special.get("NODATA") != 0 or
            float(baseline) >= 4 and (set(offsets) != set(ESA_BANDS) or not all(map(isfinite, offsets.values())))):
        raise UnresolvedRadiometry("Incomplete original product radiometry or special values")
    return quant, offsets, special


def calibration(props, key, asset, original=None, paired_state=None):
    """For a post-04.00 COG, require a measured per-asset encoding state or consistent evidence."""
    try:
        baseline = float(props["s2:processing_baseline"])
        if not isfinite(baseline) or baseline <= 0:
            raise UnresolvedRadiometry("Unknown processing baseline")
        meta = asset["raster:bands"][0]
        declared_scale, declared_offset = (float(meta[k]) for k in ("scale", "offset"))
        nodata = int(meta["nodata"])
        if not (isfinite(declared_scale) and declared_scale > 0 and isfinite(declared_offset)) or nodata != 0:
            raise UnresolvedRadiometry("Invalid Sentinel-2 asset scale, offset or nodata")
    except (KeyError, IndexError, TypeError, ValueError) as e:
        raise UnresolvedRadiometry("Missing or invalid asset radiometry") from e
    if original is not None:
        quant, offsets, special = original
        source_offset = offsets.get(key, 0.) / quant
        if not (isclose(declared_scale, 1/quant) and isclose(declared_offset, source_offset, abs_tol=1e-9)):
            raise UnresolvedRadiometry("STAC original-asset scale or offset contradicts exact product XML")
        return Calibration(1/quant, source_offset, special["NODATA"], "original SAFE XML + JP2", special.get("SATURATED"))
    applied = props.get("earthsearch:boa_offset_applied")
    if baseline < 4:
        if declared_offset != 0 or applied is True:
            raise UnresolvedRadiometry("Pre-04.00 COG has contradictory offset metadata")
        return Calibration(declared_scale, 0., nodata, "pre-04.00 COG with explicit zero offset", 65535)
    if paired_state == "unchanged" and declared_offset < 0:
        return Calibration(declared_scale, declared_offset, nodata, "exact original DNs match this COG", 65535)
    if paired_state == "offset_applied":
        return Calibration(declared_scale, 0., nodata, "exact original DNs show the COG shift", 65535)
    if not isinstance(applied, bool) or applied != (declared_offset == 0) or declared_offset > 0:
        raise UnresolvedRadiometry("Post-04.00 COG offset state is missing or contradictory")
    return Calibration(declared_scale, declared_offset, nodata, "consistent COG flag and asset metadata", 65535)


def paired_encoding(cog, original, valid, offset_dn):
    delta = cog[valid].astype(np.int32) - original[valid].astype(np.int32)
    if delta.size < 32 or not offset_dn:
        raise UnresolvedRadiometry("Insufficient paired same-product valid DNs")
    if np.all(delta == 0):
        return "unchanged"
    if np.all(delta == offset_dn):
        return "offset_applied"
    raise UnresolvedRadiometry("Paired COG DNs do not have a single supported encoding")
