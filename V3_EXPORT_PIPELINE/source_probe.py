"""Bounded official Level-2 catalogue check, without downloading any raster payloads."""
from datetime import UTC, datetime

import requests

from .contract import PRODUCTS, utc, z

CATALOG = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
DOWNLOAD = "https://download.dataspace.copernicus.eu/odata/v1/Products"


def query(start, end, bounds):
    west,south,east,north = bounds
    wkt = f"POLYGON (({west} {south},{east} {south},{east} {north},{west} {north},{west} {south}))"
    result = {}
    for gas in PRODUCTS:
        filters = ["Collection/Name eq 'SENTINEL-5P'",f"contains(Name,'L2__{gas}_')",
                   f"ContentDate/Start ge {z(start)}",f"ContentDate/Start lt {z(end)}",
                   f"OData.CSC.Intersects(area=geography'SRID=4326;{wkt}')"]
        reply = requests.get(CATALOG,params={"$filter":" and ".join(filters),"$top":32,
                              "$select":"Id,Name,ContentDate,ContentLength,PublicationDate,Online"},
                             timeout=20)
        reply.raise_for_status()
        data=reply.json()
        products=data["value"]
        for p in products:
            if not start<=utc(p["ContentDate"]["Start"])<end:
                raise ValueError("Unexpected Level-2 catalogue observation date")
            p["processing_mode"]=p["Name"].split("_")[1]
            p["published_after_window"]=utc(p["PublicationDate"])>end
        result[gas]=dict(query=reply.url,has_more="@odata.nextLink" in data,products=products)
    return dict(status="CATALOG_METADATA_ONLY",checked_utc=z(datetime.now(UTC)),
                interval=[z(start),z(end)],bounds=list(bounds),products=result,
                files_downloaded=0,note="Availability now is not issue-time availability")
