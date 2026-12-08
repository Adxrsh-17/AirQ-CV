from math import hypot

import numpy as np
from pyproj import Proj

from V3_EXPORT_PIPELINE.v84_context import earth_wind


def test_lambert_grid_relative_wind_preserves_speed_and_rotates_off_meridian():
    proj=Proj(proj='lcc',lon_0=-97.5,lat_0=38.5,lat_1=38.5,lat_2=38.5,R=6371229)
    east,north,angle=earth_wind(0,5,-97.5,40,proj)
    assert np.allclose([east,north,angle],[0,5,0],atol=1e-7)
    east,north,angle=earth_wind(0,5,-87.7,38.4,proj)
    assert abs(angle)>5 and abs(east)>.4
    assert np.isclose(hypot(east,north),5)
