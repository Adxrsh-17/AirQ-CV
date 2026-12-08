import numpy as np

from V3_EXPORT_PIPELINE.v89_native import selection
from V3_EXPORT_PIPELINE.v89_efficiency import overlap_bytes


def test_regional_screen_uses_strict_qa_and_frozen_geometry():
    lat=np.array([[13.,13.,13.],[13.01,13.01,13.01]])
    lon=np.array([[80.,80.001,81.],[80.,80.001,81.]])
    qa=np.array([[.75,.81,1.],[.91,np.nan,.95]])
    rows,inside,admitted,edge=selection(lat,lon,qa,20,40,(13.,80.),5,.75,2)
    assert inside==4 and admitted==2 and edge
    assert [(r['scanline'],r['ground_pixel']) for r in rows]==[(20,41),(21,40)]


def test_redundant_transfer_includes_nested_ranges_exactly():
    assert overlap_bytes([(0,5),(2,3),(5,7),(10,15),(15,16)])==4
    assert overlap_bytes([(0,3),(4,7),(9,11)])==0
