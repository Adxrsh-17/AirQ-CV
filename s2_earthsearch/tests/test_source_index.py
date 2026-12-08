import numpy as np
import pytest
from rasterio import Affine

from airq_s2_earthsearch.assets import RAW_CACHE_SCHEMA, atomic_json, sha
from airq_s2_earthsearch.pipeline import Grid
from airq_s2_earthsearch.source_index import IndexedWindowCache, SourceIndex


def test_index_reuses_checked_subset_and_separates_products(tmp_path):
    source = dict(href="https://example.test/native.tif", crs="EPSG:32644",
                  stac_asset={"proj:shape":[20,20],"proj:transform":[10,0,0,0,-10,200]},
                  decoding=dict(scale=.0001,offset=0.,nodata=0,evidence="test",saturated=None))
    r = tmp_path/"crop.npz"
    data = np.arange(400,dtype=np.uint16).reshape(20,20)
    np.savez(r,dn=data,valid=np.ones_like(data,bool))
    index = SourceIndex(tmp_path/"index.db")
    assert index.index_cache(tmp_path) == 0
    atomic_json(r.with_suffix(".json"),dict(asset=source,product="version1",band="B2",native_window=[0,0,20,20],
                                           transform=[10,0,0,0,-10,200],sha256=sha(r),cache_schema=RAW_CACHE_SCHEMA))
    assert index.index_cache(tmp_path) == 1
    cache = IndexedWindowCache(tmp_path,Grid("EPSG:32644",Affine(10,0,60,0,-10,140),3,3),index,cache_only=True)
    genuine = cache.read(source,"version1","B2")
    assert cache.covering_hits==1 and cache.opens==0
    np.testing.assert_allclose(genuine.data,data[2:13,2:13]*.0001,atol=1e-8)
    with pytest.raises(FileNotFoundError):
        cache.read(source,"version2","B2")
    with pytest.raises(FileNotFoundError):
        cache.read(dict(source,href="https://example.test/alternate.tif"),"version1","B2")
    r.write_bytes(b"corrupted")
    with pytest.raises(ValueError,match="checksum"):
        cache.read(source,"version1","B2")
