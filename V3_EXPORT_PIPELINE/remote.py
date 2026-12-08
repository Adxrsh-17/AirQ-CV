"""Read-only Earth Engine inventory and bounded raster computation."""
from hashlib import sha256

import numpy as np
from rasterio.io import MemoryFile
from rasterio.crs import CRS

from .contract import NODATA, OFF_DOMAIN, VALID, UNATTRIBUTED_GAP, NO_CATALOG_ASSET
from .contract import validate_remote_records, z

PROPERTIES = ("system:index","system:time_start","system:time_end","system:version")
S5P_PROPERTIES = ("PRODUCT_ID","ORBIT","PRODUCT_QUALITY","PROCESSING_STATUS",
                  "PROCESSOR_VERSION","ALGORITHM_VERSION","HARP_VERSION",
                  "L3_PROCESSING_TIME","BUILD_DATE","TRACKING_ID","SPATIAL_RESOLUTION")
S2_PROPERTIES = ("PRODUCT_ID","GRANULE_ID","GENERATION_TIME","PROCESSING_BASELINE",
                 "CLOUDY_PIXEL_PERCENTAGE","DATATAKE_IDENTIFIER","MGRS_TILE")


def initialize(project, adc=False):
    import ee

    if adc:
        import google.auth

        credentials, _ = google.auth.default(scopes=[
            "https://www.googleapis.com/auth/earthengine.readonly",
            "https://www.googleapis.com/auth/cloud-platform.read-only",
        ])
        ee.Initialize(credentials=credentials,project=project)
    else:
        ee.Initialize(project=project)
    ee.data.setDeadline(60_000)
    return ee


def rectangle(ee, grid):
    return ee.Geometry.Rectangle(grid.bounds,proj=grid.ee_crs,geodesic=False)


def inventory(ee, collection, region, start, end, limit, properties):
    images = ee.ImageCollection(collection).filterBounds(region).filterDate(z(start),z(end))

    def describe(obj):
        img = ee.Image(obj)
        return ee.Dictionary({"properties":img.toDictionary([*PROPERTIES,*properties])})

    return images.sort("system:index").toList(limit+1).map(describe).getInfo()


def finite(image):
    return image.updateMask(image.subtract(image).eq(0))


def reduce(ee, image, projection, reducer):
    return image.reduceResolution(reducer,bestEffort=False,maxPixels=4096).reproject(projection)


def area_fraction(ee, image, projection):
    return reduce(ee,image.multiply(0).add(1),projection,ee.Reducer.sum())


def pack(ee, images, fields, projection, *, sums=()):
    blank = (ee.Image.constant([0]*len(fields)).rename(fields).toDouble()
             .setDefaultProjection(projection).updateMask(ee.Image.constant(0)))
    stack = ee.ImageCollection.fromImages([blank, *(image.toDouble() for image in images)])
    count_bands = [f"{field}_count" for field in fields]
    counts = stack.count().unmask(0,sameFootprint=False).rename(count_bands)
    values = stack.mean()
    if sums:
        values = values.addBands(stack.select(list(sums)).sum(),overwrite=True)
    values = values.select(fields).unmask(float(NODATA),sameFootprint=False)
    support = counts.gt(0).rename([f"{field}_valid" for field in fields])
    return ee.Image.cat(values,counts,support).toFloat()


def s5p_request(ee, policy, grid, start, end, config):
    collection = policy["collection"]
    limit = config["max_s5p_sources_per_product_window"]
    candidates = inventory(ee,collection,rectangle(ee,grid),start,end,limit,S5P_PROPERTIES)
    records = validate_remote_records(candidates,collection,start,end,limit=limit,
                                     key=lambda p:p.get("ORBIT"),time_rule="whole_orbit")
    projection = ee.Projection(grid.ee_crs,list(grid.transform))
    fields = ["column","accepted_area_fraction",*policy["diagnostics"]]
    images = []
    for record in records:
        raw = ee.Image(record["asset_id"])
        column = finite(raw.select(policy["band"])).rename("column")
        support = area_fraction(ee,column,projection)
        accepted = support.gte(config["minimum_orbit_coverage"])
        parts = [reduce(ee,column,projection,ee.Reducer.mean()).updateMask(accepted),
                 support.rename("accepted_area_fraction").updateMask(accepted)]
        for band in policy["diagnostics"]:
            value = finite(raw.select(band)).updateMask(column.mask())
            parts.append(reduce(ee,value,projection,ee.Reducer.mean()).updateMask(accepted))
        images.append(ee.Image.cat(*parts))
    return pack(ee,images,fields,projection), fields, records, candidates


def download(ee, image, fields, grid):
    band_ids = [*fields,*[f"{f}_count" for f in fields],*[f"{f}_valid" for f in fields]]
    size = grid.width*grid.height*len(band_ids)*4
    if size > 48_000_000 or max(grid.shape)>32768:
        raise ValueError("Pilot computePixels request exceeds reviewed size")
    payload = ee.data.computePixels(dict(expression=image,fileFormat="GEO_TIFF",
                                        bandIds=band_ids,grid=grid.ee_grid(),
                                        workloadTag="airq-v3-bounded-pilot"))
    with MemoryFile(payload) as mem, mem.open() as src:
        if (src.count != len(band_ids) or (src.height,src.width)!=grid.shape
                or src.crs != CRS.from_string(grid.crs)
                or not np.allclose(tuple(src.transform)[:6],grid.transform,rtol=0,atol=1e-8)):
            raise ValueError("Earth Engine response did not preserve the requested raster grid")
        names = src.descriptions
        if any(names) and tuple(names) != tuple(band_ids):
            raise ValueError("Earth Engine returned unexpected band descriptions or order")
        result = src.read()
    return result,sha256(payload).hexdigest()


def decode(raw, fields, domain, eligible, candidate_count):
    """Decode independently exported masks and contributor counts before publication."""
    size = len(fields)
    if raw.shape != (3*size,*domain.shape):
        raise ValueError("Transport shape does not match planned fields and grid")
    data, raw_counts, validity = np.split(raw,3)
    if not (np.isfinite(raw_counts).all() and (raw_counts>=0).all()
            and (raw_counts<=min(eligible,65535)).all()
            and np.equal(raw_counts,np.floor(raw_counts)).all()):
        raise ValueError("Invalid contributor counts")
    if not np.isin(validity,[0,1]).all():
        raise ValueError("Non-binary validity")
    valid = validity.astype(bool)
    counts = raw_counts.astype(np.uint16)
    np.testing.assert_array_equal(valid, counts > 0, err_msg="Mask and contributor count disagree")
    np.testing.assert_array_equal(valid, np.isfinite(data) & (data != NODATA),
                                  err_msg="Mask and transported missing values disagree")
    if not np.equal(data[~valid],NODATA).all():
        raise ValueError("Unexpected missing-value encoding")
    valid &= domain[None]
    counts[:,~domain] = 0
    values = np.where(valid,data,np.nan).astype(np.float32)
    gap = UNATTRIBUTED_GAP if candidate_count else NO_CATALOG_ASSET
    status = np.where(domain[None],np.where(valid,VALID,gap),OFF_DOMAIN).astype(np.uint8)
    return dict(values=values,valid=valid,contributor_count=counts,status=status)
