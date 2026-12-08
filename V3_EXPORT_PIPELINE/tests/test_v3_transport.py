import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.io import MemoryFile

from V3_EXPORT_PIPELINE.contract import Grid
from V3_EXPORT_PIPELINE.remote import download


def test_transport_rejects_unexpected_affine_and_decodes_expected_grid():
    grid=Grid("EPSG:6933",(5000,0,7355000,0,-5000,1715000),2,2)
    cube=np.zeros((3,2,2),np.float32)
    fields=["column"]
    with MemoryFile() as input_tiff:
        with input_tiff.open(driver="GTiff",width=2,height=2,count=3,dtype="float32",
                             crs=grid.crs,transform=grid.affine) as src:
            src.write(cube)
            src.descriptions=("column","column_count","column_valid")
        payload = input_tiff.read()

        class Response:
            def computePixels(self,params):
                assert params["fileFormat"]=="GEO_TIFF"
                assert params["bandIds"]==["column","column_count","column_valid"]
                if "crsWkt" in params["grid"]:
                    assert CRS.from_wkt(params["grid"]["crsWkt"]) == CRS.from_epsg(6933)
                    assert "crsCode" not in params["grid"]
                return payload

        class Service:
            data=Response()

        decoded,checksum=download(Service(),object(),fields,grid)
        np.testing.assert_array_equal(decoded,cube)
        assert len(checksum)==64
        with pytest.raises(ValueError,match="grid"):
            download(Service(),object(),fields,Grid("EPSG:4326",grid.transform,2,2))
