import numpy as np
from V3_EXPORT_PIPELINE.contract import HERE,read_json,load_boundary,target_grid
from V3_EXPORT_PIPELINE.covariates import grid_tiles
from V3_EXPORT_PIPELINE.s2_recovery import assemble_tile, subgrid


def test_local_merge_uses_valid_per_granule_indices():
    bands=["B2","B3","B4","B8","B11","B12"]
    values=np.stack([np.ones((6,2,2)),np.ones((6,2,2))])
    values[0,3]=3.
    values[1,2]=3.
    values[1,3]=9.
    values[1,4,0,0]=np.nan
    mask=np.array([[True,True],[True,False]])
    names,data=assemble_tile(values,bands,mask,2)
    assert names==[*bands,"NDVI","NDBI","NDMI"]
    assert data["values"][6,0,0]==0.5
    assert data["contributor_count"][7,0,0]==1
    assert data["contributor_count"][3,0,0]==2
    assert np.isnan(data["values"][:,1,1]).all()
    assert (data["status"][:,1,1]==0).all()
    np.testing.assert_array_equal(data["values"][7],-data["values"][8])


def test_configurable_partition_owns_each_grid_cell_once():
    grid,_=target_grid(read_json(HERE/"pilot.json"),load_boundary())
    for n in (4,8,12):
        hits=np.zeros(grid.shape,dtype=np.uint8)
        for ri,cj,tile in grid_tiles(grid,n):
            assert tile==subgrid(grid,ri.start,cj.start,ri.stop-ri.start,cj.stop-cj.start)
            hits[ri,cj]+=1
        np.testing.assert_array_equal(hits,1)
