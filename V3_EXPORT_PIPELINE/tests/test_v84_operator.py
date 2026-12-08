import numpy as np
import pytest
from shapely.geometry import box

from V3_EXPORT_PIPELINE.v84_operator import (
    G, MOLE, bracket, footprint_weights, partial_moles, pressure_interfaces, remap, retrieval_column,
)


def test_hybrid_pressure_and_conservative_mass_remap():
    p=pressure_interfaces([0,0,0],[0,.4,1],[100000])
    q=partial_moles([[1e-8],[2e-8]],p,'CO')[:,0]
    assert np.isclose(q.sum(),(1e-8*40000+2e-8*60000)/(G*MOLE['CO']))
    shifted=remap(q,p[:,0],[0,20000,50000,100000])
    assert np.isclose(q.sum(),shifted.sum())
    with pytest.raises(ValueError,match='beyond'):
        remap(q,p[:,0],[0,20000,110000])


def test_retrieval_operator_species_and_clock_guards():
    assert retrieval_column('NO2',[100,2,3],[1,1,1],tropopause=[False,True,True],amf_total=2,amf_trop=1)==10
    assert retrieval_column('CO',[1,3],[1,.5],prior=[1,1],prior_column=1.5)==2.5
    assert retrieval_column('SO2',[2,3],[.25,1],so2_mode='1km')==3.5
    with pytest.raises(ValueError,match='plume'):
        retrieval_column('SO2',[2,3],[.25,1])
    with pytest.raises(ValueError,match='bracket'):
        bracket([1],[3],1.1)


def test_partial_footprint_and_equal_adjacent_overlap():
    weights=footprint_weights([(12.8,80.0),(12.8,80.4)],.4,.4,box(80.18,12.78,80.22,12.82))
    np.testing.assert_allclose(weights,[.5,.5],atol=1e-9)
    with pytest.raises(ValueError,match='coverage'):
        footprint_weights([(12.8,80.0)],.4,.4,box(80.18,12.78,80.22,12.82))
